"""交互顺序生命周期、兴趣记忆独立评分、校准融合和模型加载。

五级状态与候选评分集中在此；纯 FMRec 和基线训练代码保持独立。
"""

import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from server_train import (
    build_model,
    catalog_signature,
    load_checkpoint,
    shared_hash,
)


def inverse_softplus(value):
    """计算 softplus 的逆值，用于初始化受正数约束的参数。"""
    return value + math.log(-math.expm1(-value))


def deterministic_prefix_sum(values, dim):
    """按固定加法顺序沿指定维度计算包含当前位置的前缀和。"""
    result = values
    offset = 1
    while offset < values.size(dim):
        result = torch.cat(
            (
                result.narrow(dim, 0, offset),
                result.narrow(dim, offset, values.size(dim) - offset)
                + result.narrow(dim, 0, values.size(dim) - offset),
            ),
            dim=dim,
        )
        offset *= 2
    return result


DEFAULTS = dict(
    burst_cap=5.0,
    burst_power=1.5,
    burst_reset_gap=3,
    activity_horizon=12.0,
    evidence_horizon=80.0,
    activity_scale=3.0,
    activity_up=[0.25, 0.40, 0.55],
    down_ratio=0.5,
    recovery_ratio=0.35,
    recovery_activity_ratio=0.8,
    fresh_bursts=[1, 2, 2],
    recovery_bursts=1,
    min_dwell=2,
    activity_power=1.0,
    record_trace=True,
    discount_memory=True,
    activity_source="evidence",
)


def logit(x):
    """将开区间 (0, 1) 内的概率转换为对数几率。"""
    return math.log(x / (1 - x))


class AdaptiveLifecycle(nn.Module):
    """基于可见交互顺序维护五级状态、折扣证据和活跃度。"""

    def __init__(
        self,
        hidden_size,
        num_interests=8,
        promote=(4.0, 8.0, 12.0),
        degrade_gap=8.0,
        temperature=0.5,
        weighting="activity",
        options=None,
    ):
        """初始化兴趣原型、可学习门槛与状态重放选项。"""
        super().__init__()
        if (
            type(num_interests) is not int
            or num_interests < 2
            or temperature <= 0
        ):
            raise ValueError("num_interests >= 2 and temperature > 0 required")
        if len(promote) != 3 or not 1 < promote[0] < promote[1] < promote[2]:
            raise ValueError("Ordered promotion thresholds required")
        if degrade_gap < 1 or weighting not in ("activity", "memory"):
            raise ValueError("Invalid degradation gap or weighting")
        self.num_interests = num_interests
        self.temperature = temperature
        self.weighting = weighting
        self.last_stats = None
        self.prototypes = nn.Parameter(torch.empty(num_interests, hidden_size))
        nn.init.normal_(self.prototypes, std=hidden_size**-0.5)
        increments = (
            promote[0] - 1,
            promote[1] - promote[0],
            promote[2] - promote[1],
        )
        self.raw_promote = nn.Parameter(
            torch.tensor([inverse_softplus(x) for x in increments])
        )
        self.raw_gap = nn.Parameter(
            torch.tensor(inverse_softplus(max(degrade_gap - 1, 1e-4)))
        )
        self.raw_weight_increments = nn.Parameter(
            torch.tensor(
                [inverse_softplus(x) for x in (0.15, 0.20, 0.30, 0.35)]
            )
        )
        for name, value in [
            ("temperature", temperature),
            ("degrade_gap", degrade_gap),
            *[("promote", v) for v in promote],
        ]:
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(name + " must be finite")
        options = options or {}
        if set(options) - set(DEFAULTS):
            raise ValueError(
                "Unknown adaptive lifecycle options: "
                + str(set(options) - set(DEFAULTS))
            )
        cfg = dict(DEFAULTS, **options)
        # Missing option preserves historical checkpoint behavior. New server
        # configs explicitly separate raw activity from discounted evidence.
        if cfg["activity_source"] not in ("raw", "evidence"):
            raise ValueError("activity_source must be raw or evidence")
        for name in (
            "burst_cap",
            "burst_power",
            "activity_horizon",
            "evidence_horizon",
            "activity_scale",
            "activity_power",
            "down_ratio",
            "recovery_ratio",
            "recovery_activity_ratio",
        ):
            if isinstance(cfg[name], bool) or not math.isfinite(cfg[name]):
                raise ValueError(name + " must be finite")
        for key in ("burst_reset_gap", "recovery_bursts", "min_dwell"):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(key + " must be a positive integer")
        if len(cfg["fresh_bursts"]) != 3 or any(
            type(x) is not int or x < 1 for x in cfg["fresh_bursts"]
        ):
            raise ValueError(
                "fresh_bursts must contain three positive integers"
            )
        for key in ("record_trace", "discount_memory"):
            if type(cfg[key]) is not bool:
                raise ValueError(key + " must be boolean")
        for key in ("down_ratio", "recovery_ratio", "recovery_activity_ratio"):
            if not 0 < cfg[key] < 1:
                raise ValueError(key + " must be in (0,1)")
        for key in (
            "activity_horizon",
            "evidence_horizon",
            "activity_scale",
            "activity_power",
        ):
            if not math.isfinite(cfg[key]) or cfg[key] <= 0:
                raise ValueError("Invalid " + key)
        if cfg["activity_power"] < 1:
            raise ValueError(
                "activity_power must be >= 1 for finite "
                "derivatives at zero activity"
            )
        if cfg["burst_cap"] < 3 or cfg["burst_power"] <= 1:
            raise ValueError("burst_cap >= 3 and burst_power > 1 required")
        up = cfg["activity_up"]
        if len(up) != 3 or not 0 < up[0] < up[1] < up[2] < 1:
            raise ValueError("activity_up must be ordered in (0,1)")
        self.options = cfg
        self.raw_burst_cap = nn.Parameter(
            torch.tensor(inverse_softplus(cfg["burst_cap"] - 2))
        )
        self.raw_burst_power = nn.Parameter(
            torch.tensor(inverse_softplus(cfg["burst_power"] - 1))
        )
        for key in (
            "activity_horizon",
            "evidence_horizon",
            "activity_scale",
            "activity_power",
        ):
            value = (
                max(cfg[key] - 1, 1e-4)
                if key == "activity_power"
                else cfg[key]
            )
            self.register_parameter(
                "raw_" + key,
                nn.Parameter(torch.tensor(inverse_softplus(value))),
            )
        # Positive gaps on a logit scale keep all three activity gates ordered.
        logits = [logit(x) for x in up]
        self.activity_up_base = nn.Parameter(torch.tensor(logits[0]))
        self.raw_activity_up_steps = nn.Parameter(
            torch.tensor(
                [
                    inverse_softplus(logits[1] - logits[0]),
                    inverse_softplus(logits[2] - logits[1]),
                ]
            )
        )
        for key in ("down_ratio", "recovery_ratio", "recovery_activity_ratio"):
            self.register_parameter(
                "raw_" + key, nn.Parameter(torch.tensor(logit(cfg[key])))
            )

    def thresholds(self):
        """返回初次晋升门槛、降级间隔及较低的恢复门槛。"""
        promote = 1 + deterministic_prefix_sum(F.softplus(self.raw_promote), 0)
        return (
            promote,
            1 + F.softplus(self.raw_gap),
            promote * self.raw_recovery_ratio.sigmoid(),
        )

    def state_weights(self):
        """返回按 S0 到 S4 顺序排列的单调等级权重。"""
        weights = deterministic_prefix_sum(
            F.softplus(self.raw_weight_increments), 0
        )
        return torch.cat((weights.new_zeros(1), weights / weights[-1]))

    def learned_parameters(self):
        """将原始训练参数转换为满足范围约束的有效参数。"""
        cap = 2 + F.softplus(self.raw_burst_cap)
        # Avoid an integer-boundary initialization error from float softplus.
        cap_integer = torch.ceil(cap.detach() - 1e-6).clamp_min(3)
        cap_ste = cap_integer + (cap - cap.detach())
        steps = F.softplus(self.raw_activity_up_steps)
        up = torch.stack(
            (
                self.activity_up_base,
                self.activity_up_base + steps[0],
                self.activity_up_base + steps[0] + steps[1],
            )
        ).sigmoid()
        return dict(
            cap=cap,
            cap_integer=cap_integer,
            cap_ste=cap_ste,
            burst_power=1 + F.softplus(self.raw_burst_power),
            activity_up=up,
            activity_down=up * self.raw_down_ratio.sigmoid(),
            recovery_ratio=self.raw_recovery_ratio.sigmoid(),
            recovery_activity_ratio=self.raw_recovery_activity_ratio.sigmoid(),
            **{
                k: F.softplus(getattr(self, "raw_" + k))
                + (1 if k == "activity_power" else 0)
                for k in (
                    "activity_horizon",
                    "evidence_horizon",
                    "activity_scale",
                    "activity_power",
                )
            },
        )

    def burst_evidence(self, assignments, valid):
        """An interest burst resets only after >= reset_gap unrelated events.

        Event weights: [1, decreasing..., 0, 0,...]. Unknown final events of
        Shorter bursts are never retrospectively zeroed, because doing so
        would leak future events.
        """
        occurred = (assignments.detach() > 0.5) & valid.unsqueeze(-1)
        positions = torch.arange(
            1, valid.size(1) + 1, device=valid.device
        ).view(1, -1, 1)
        latest = torch.where(occurred, positions, 0).cummax(1).values
        previous = F.pad(latest[:, :-1], (0, 0, 1, 0))
        starts = occurred & (
            (previous == 0)
            | ((positions - previous - 1) >= self.options["burst_reset_gap"])
        )
        count = occurred.long().cumsum(1)
        anchor = torch.where(starts, count - 1, 0).cummax(1).values
        ordinal = (count - anchor).clamp_min(1).to(assignments.dtype)
        pars = self.learned_parameters()
        base = (1 - (ordinal - 1) / (pars["cap_ste"] - 1)).clamp_min(0)
        discount = base.pow(pars["burst_power"])
        effective = assignments * valid.unsqueeze(-1) * discount
        return effective, starts, discount * occurred, pars

    def state_from_assignments(self, assignments, valid):
        """重放完整可见前缀，返回状态概率与逐兴趣统计。"""
        if (
            assignments.ndim != 3
            or assignments.size(1) < 1
            or valid.shape != assignments.shape[:2]
        ):
            raise ValueError(
                "Nonempty assignments [B,H,K] and valid [B,H] required"
            )
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Lifecycle history must be right padded")
        effective, starts, event_weights, pars = self.burst_evidence(
            assignments, valid
        )
        promote, patience, _ = self.thresholds()
        shape = (assignments.size(0), assignments.size(2))
        zeros = assignments.new_zeros(shape)
        state = torch.zeros(shape, device=assignments.device, dtype=torch.long)
        peak = state.clone()
        low = state.clone()
        age = state.clone()
        episodes = state.clone()
        seen = state.bool()
        short = zeros
        fresh = zeros
        recovery = zeros
        raw_count = zeros
        probability = F.one_hot(state, 5).to(assignments.dtype)
        upgrades = state.clone()
        restores = state.clone()
        demotions = state.clone()
        state_trace = []
        activity_trace = []
        short_decay = torch.exp(-1 / pars["activity_horizon"])
        long_decay = torch.exp(-1 / pars["evidence_horizon"])
        fresh_bursts = torch.tensor(
            self.options["fresh_bursts"], device=state.device
        )
        for index in range(assignments.size(1)):
            update = valid[:, index, None]
            support = effective[:, index]
            raw = assignments[:, index] * update
            seen = seen | (raw.detach() > 0.5)
            raw_count = raw_count + raw
            activity_support = (
                raw if self.options["activity_source"] == "raw" else support
            )
            short = torch.where(
                update, short * short_decay + activity_support, short
            )
            fresh = torch.where(update, fresh * long_decay + support, fresh)
            recovery = torch.where(
                update, recovery * short_decay + support, recovery
            )
            activity = -torch.expm1(-short / pars["activity_scale"])
            episodes = episodes + (starts[:, index] & update).long()
            age = age + update.long()
            # First occurrence establishes S1; no one-event jump to higher
            # levels.
            just_seen = (state == 0) & seen & update
            current = torch.where(just_seen, 1, state)
            boundary = (current - 1).clamp(0, 2)
            recovering = current < peak
            threshold = promote[boundary] * torch.where(
                recovering, pars["recovery_ratio"], 1.0
            )
            evidence = torch.where(recovering, recovery, fresh)
            activity_up = pars["activity_up"][boundary] * torch.where(
                recovering, pars["recovery_activity_ratio"], 1.0
            )
            needed = torch.where(
                recovering,
                self.options["recovery_bursts"],
                fresh_bursts[boundary],
            )
            eligible = (
                (current > 0)
                & (current < 4)
                & (episodes >= needed)
                & (~just_seen)
                & update
            )
            # A lower activity threshold for demotion supplies hysteresis.
            down_gate = pars["activity_down"][(current - 2).clamp(0, 2)]
            is_low = (
                (current > 1)
                & (activity.detach() < down_gate.detach())
                & update
            )
            low = torch.where(update, torch.where(is_low, low + 1, 0), low)
            down = (
                (current > 1)
                & (low >= patience.detach())
                & (age >= self.options["min_dwell"])
                & update
            )
            up = (
                eligible
                & (evidence.detach() >= threshold.detach())
                & (activity.detach() >= activity_up.detach())
                & (~down)
            )
            next_state = (current + up.long() - down.long()).clamp(0, 4)
            upgrades = upgrades + (up & ~recovering).long()
            restores = restores + (up & recovering).long()
            demotions = demotions + down.long()
            # Causal surrogate transition, preserving exact hard forward
            # states.
            up_soft = (
                torch.sigmoid((evidence - threshold) / self.temperature)
                * torch.sigmoid((activity - activity_up) / 0.1)
                * eligible
            )
            down_soft = (
                torch.sigmoid(
                    (low.to(short.dtype) - patience) / self.temperature
                )
                * torch.sigmoid((down_gate - activity) / 0.1)
                * (current > 1)
                * update
            )
            up_soft = up_soft * (1 - down_soft)
            previous = torch.where(
                just_seen.unsqueeze(-1),
                F.one_hot(current, 5).to(short.dtype),
                probability,
            )
            shifted_up = F.pad(previous[..., :-1], (1, 0))
            shifted_down = F.pad(previous[..., 1:], (0, 1))
            proxy = previous + (
                up_soft.unsqueeze(-1) * (shifted_up - previous)
                + down_soft.unsqueeze(-1) * (shifted_down - previous)
            )
            probability = F.one_hot(next_state, 5).to(short.dtype) + (
                proxy - proxy.detach()
            )
            changed = up | down
            fresh = torch.where(changed, 0.0, fresh)
            recovery = torch.where(changed, 0.0, recovery)
            episodes = torch.where(changed, 0, episodes)
            low = torch.where(changed, 0, low)
            age = torch.where(changed, 0, age)
            state = next_state
            peak = torch.maximum(peak, state)
            if self.options["record_trace"]:
                state_trace.append(state.detach())
                activity_trace.append(activity.detach())
        positions = torch.arange(
            1, valid.size(1) + 1, device=valid.device
        ).view(1, -1, 1)
        latest = torch.where(
            (assignments.detach() > 0.5) & valid.unsqueeze(-1), positions, 0
        ).amax(1)
        gap = (
            (valid.sum(1, keepdim=True) - latest).clamp_min(0).to(short.dtype)
        )
        stats = dict(
            states=state.detach(),
            counts=raw_count.detach(),
            gaps=gap.detach(),
            ever_mature=(peak == 4),
            historical_peak=peak.detach(),
            recovery_count=recovery.detach(),
            promote=promote.detach(),
            degrade_gap=patience.detach(),
            repromote=(promote * pars["recovery_ratio"]).detach(),
            activity=activity,
            effective_assignments=effective,
            event_weights=event_weights.detach(),
            fresh_upgrades=upgrades.detach(),
            recovery_upgrades=restores.detach(),
            demotions=demotions.detach(),
            effective_counts=effective.sum(1).detach(),
        )
        if self.options["record_trace"]:
            stats.update(
                state_trace=torch.stack(state_trace, 1),
                activity_trace=torch.stack(activity_trace, 1),
            )
        return probability, stats

    def recommendation_weights(self, assignment, valid, probabilities, stats):
        """结合等级和活跃度计算兴趣权重及总体置信度。"""
        seen = stats["counts"] > 0
        base = probabilities @ self.state_weights()
        activity = stats["activity"]
        if self.weighting == "memory":
            weights = seen.to(base.dtype)
        else:
            weights = (
                base
                * activity.pow(self.learned_parameters()["activity_power"])
                * seen
            )
        confidence = weights.sum(1, keepdim=True) / seen.sum(
            1, keepdim=True
        ).clamp_min(1)
        return (
            weights,
            confidence,
            dict(
                maturity_weights=base.detach(),
                activity_gates=activity.detach(),
                memory_floors=torch.zeros_like(base),
                calculated_context_confidence=confidence.detach(),
            ),
        )

    def summary(self):
        """将最近一次重放统计转换为可序列化的诊断摘要。"""
        if self.last_stats is None:
            return {}
        stats = self.last_stats
        pars = self.learned_parameters()
        return dict(
            version="adaptive_v2",
            activity_source=self.options["activity_source"],
            state_counts={
                f"S{s}": int((stats["states"] == s).sum()) for s in range(5)
            },
            promotion_thresholds=stats["promote"].cpu().tolist(),
            recovery_thresholds=stats["repromote"].cpu().tolist(),
            degrade_patience=float(stats["degrade_gap"]),
            burst_cap=float(pars["cap"].detach()),
            burst_cap_integer=int(pars["cap_integer"]),
            burst_power=float(pars["burst_power"].detach()),
            mean_activity=float(stats["activity"].mean()),
            mean_context_confidence=float(stats["context_confidence"].mean()),
            fresh_upgrades=int(stats["fresh_upgrades"].sum()),
            recovery_upgrades=int(stats["recovery_upgrades"].sum()),
            demotions=int(stats["demotions"].sum()),
            raw_visits=float(stats["counts"].sum()),
            effective_visits=float(stats["effective_counts"].sum()),
            activity_up=pars["activity_up"].detach().cpu().tolist(),
            activity_down=pars["activity_down"].detach().cpu().tolist(),
            state_weights=self.state_weights().detach().cpu().tolist(),
        )


# ---- 独立候选评分与冻结模型加载 ----


def head_kwargs(config):
    """从融合配置提取评分分支构造参数，并补齐版本默认值。"""
    keys = (
        "num_interests",
        "promote",
        "degrade_gap",
        "routing_temperature",
        "match_temperature",
        "candidate_chunk",
    )
    return dict(
        **{k: config[k] for k in keys},
        lifecycle_version=config.get("lifecycle_version", "adaptive_v2"),
        lifecycle_options=config.get("lifecycle_options", {}),
    )


class LifecycleScoreHead(nn.Module):
    """将历史路由到潜在兴趣，重放状态，然后为全部候选分别打分。

    采用加权 log-sum-exp 聚合多个兴趣，而非先把它们平均成单一向量。
    temperature 控制候选与某一个兴趣高度匹配时的响应程度。
    """

    def __init__(
        self,
        hidden_size,
        num_interests=8,
        promote=(4.0, 8.0, 12.0),
        degrade_gap=8.0,
        routing_temperature=0.5,
        match_temperature=0.2,
        candidate_chunk=2048,
        lifecycle_version="adaptive_v2",
        lifecycle_options=None,
    ):
        """配置兴趣状态机、余弦匹配温度和候选分块大小。"""
        super().__init__()
        if match_temperature <= 0 or candidate_chunk < 1:
            raise ValueError(
                "Positive match_temperature and candidate_chunk required"
            )
        if lifecycle_version != "adaptive_v2":
            raise ValueError(
                "Only current adaptive_v2 is supported; old code is archived"
            )
        self.lifecycle_version = lifecycle_version
        self.lifecycle = AdaptiveLifecycle(
            hidden_size,
            num_interests,
            promote,
            degrade_gap,
            routing_temperature,
            options=lifecycle_options,
        )
        self.match_temperature = match_temperature
        self.candidate_chunk = candidate_chunk

    def forward(self, history_ids, frozen_item_weight):
        """用右侧填充的完整历史和冻结嵌入表计算候选分数。"""
        if history_ids.ndim != 2 or history_ids.size(1) < 1:
            raise ValueError(
                "history_ids must be a nonempty right-padded [B,H] tensor"
            )
        if history_ids.dtype != torch.long:
            raise ValueError("History IDs must be int64")
        valid = history_ids.ne(0)
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError(
                "Complete history must be right padded, without internal zeros"
            )
        # 明确断开对基线嵌入表的梯度；模型本身也会被冻结。
        weight = frozen_item_weight.detach()
        history_rep = F.embedding(history_ids, weight)
        prototypes = F.normalize(self.lifecycle.prototypes, dim=-1)
        logits = F.linear(F.normalize(history_rep, dim=-1), prototypes)
        soft = F.softmax(logits / self.lifecycle.temperature, dim=-1)
        hard = F.one_hot(soft.argmax(-1), self.lifecycle.num_interests).to(
            soft.dtype
        )
        assignment = (hard + (soft - soft.detach())) * valid.unsqueeze(-1)
        probability, stats = self.lifecycle.state_from_assignments(
            assignment, valid
        )
        interest_weights, confidence, weight_stats = (
            self.lifecycle.recommendation_weights(
                assignment, valid, probability, stats
            )
        )
        memory_assignment = (
            stats["effective_assignments"]
            if self.lifecycle.options["discount_memory"]
            else assignment
        )
        mass = memory_assignment.sum(1)
        memory = torch.einsum("bhk,bhd->bkd", memory_assignment, history_rep)
        memory = F.normalize(memory / mass.clamp_min(1).unsqueeze(-1), dim=-1)
        # 无历史时给 logsumexp 一个有限的占位输入，输出与置信度随后置零。
        has_history = valid.any(1, keepdim=True)
        safe_weights = torch.where(
            has_history, interest_weights, torch.ones_like(interest_weights)
        )
        # 未见兴趣保留极小数只为对数稳定；其贡献近似为零，不构造假交互。
        log_weights = safe_weights.clamp_min(1e-12).log()
        log_mass = safe_weights.sum(1, keepdim=True).clamp_min(1e-12).log()
        catalog = F.normalize(weight, dim=-1)
        parts = []
        for first in range(0, catalog.size(0), self.candidate_chunk):
            similarity = torch.einsum(
                "bkd,id->bki",
                memory,
                catalog[first : first + self.candidate_chunk],
            )
            values = self.match_temperature * (
                torch.logsumexp(
                    similarity / self.match_temperature
                    + log_weights.unsqueeze(-1),
                    dim=1,
                )
                - log_mass
            )
            parts.append(
                torch.where(has_history, values, torch.zeros_like(values))
            )
        self.lifecycle.last_stats = {
            **stats,
            **weight_stats,
            "weights": interest_weights.detach(),
            "context_confidence": confidence.detach(),
            "state_weights": self.lifecycle.state_weights().detach(),
        }
        # Diagnostics must never retain the replay autograd graph.
        self.lifecycle.last_stats = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in self.lifecycle.last_stats.items()
        }
        return torch.cat(parts, dim=1), confidence


def fuse_scores(baseline, lifecycle, alpha, confidence=None):
    """先按真实物品列校准两路尺度，再作凸组合；填充 ID 0 不参与统计。

    以原始 FMRec 分数为坐标：s = sFM + a*stdFM*(zLC-zFM)。
    a=alpha*confidence。a=0 时直接复制原分数，保证逐位相等。
    不屏蔽已交互物品，以保持与现有全物品评估协议一致。
    """
    if (
        baseline.shape != lifecycle.shape
        or baseline.ndim != 2
        or baseline.size(1) < 2
    ):
        raise ValueError("Matching full-catalog [B,I+1] scores required")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if (
        not torch.isfinite(baseline).all()
        or not torch.isfinite(lifecycle).all()
    ):
        raise FloatingPointError(
            "Non-finite input score; no score replaced or batch skipped"
        )
    if confidence is not None:
        if confidence.shape != (baseline.size(0), 1):
            raise ValueError("confidence must be [B,1]")
        if (
            not torch.isfinite(confidence).all()
            or (confidence < 0).any()
            or (confidence > 1).any()
        ):
            raise ValueError("confidence must be finite and in [0,1]")
    if alpha == 0:
        result = baseline.clone()
    else:
        fm = baseline[:, 1:]
        lc = lifecycle[:, 1:]
        mean = fm.mean(-1, keepdim=True)
        scale = fm.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        fm_z = (fm - mean) / scale
        lc_z = (lc - lc.mean(-1, keepdim=True)) / lc.std(
            -1, keepdim=True, unbiased=False
        ).clamp_min(1e-6)
        amount = alpha if confidence is None else alpha * confidence
        result = baseline.clone()
        result[:, 1:] = fm + amount * scale * (lc_z - fm_z)
    if not torch.isfinite(result[:, 1:]).all():
        raise FloatingPointError(
            "Non-finite calibrated real-item scores; finite "
            "inputs may have overflowed"
        )
    result[:, 0] = -torch.inf
    return result


class FrozenScoreFusion(nn.Module):
    """只训练 head，禁止旧生命周期条件注入，基线始终采用 eval 模式。"""

    def __init__(self, baseline, head, confidence_gate=True):
        """冻结纯 FMRec，并连接可训练的独立兴趣评分分支。"""
        super().__init__()
        if getattr(baseline, "interest_lifecycle", None) is not None:
            raise ValueError(
                "Independent fusion requires a pure FMRec "
                "baseline, without lifecycle injection"
            )
        self.baseline = baseline.requires_grad_(False).eval()
        self.head = head
        self.confidence_gate = confidence_gate

    def train(self, mode=True):
        """切换分支训练模式，同时保持基线处于评估模式。"""
        super().train(mode)
        self.baseline.eval()
        return self

    def baseline_scores(self, tokens):
        """在关闭梯度的条件下计算 FMRec 全目录分数。"""
        with torch.no_grad():
            unused_labels = tokens.new_zeros((tokens.size(0), 1))
            representation = self.baseline(
                tokens, unused_labels, train_flag=False
            )[1]
            scores = self.baseline.fm_rep_pre(representation)
        return scores

    def lifecycle_scores(self, history):
        """使用冻结的物品嵌入表计算兴趣分数和置信度。"""
        return self.head(history, self.baseline.item_embeddings.weight)

    def forward(self, tokens, history, alpha):
        """分别计算两路分数，再按 alpha 和置信度校准融合。"""
        baseline = self.baseline_scores(tokens)
        lifecycle, confidence = self.lifecycle_scores(history)
        return fuse_scores(
            baseline,
            lifecycle,
            alpha,
            confidence if self.confidence_gate else None,
        )


def load_frozen_baseline(path, device, data, dataset, require_full_data=False):
    """读取 server_train.py 保存的纯基线 best.pt；拒绝把扩展模型伪装为基线。"""
    saved = load_checkpoint(path)
    if (
        not isinstance(saved, dict)
        or not {"args", "model_state_dict"} <= saved.keys()
    ):
        raise ValueError(
            "Expected server_train.py best.pt with args and model_state_dict"
        )
    values = (
        saved["args"]
        if isinstance(saved["args"], dict)
        else vars(saved["args"])
    )
    if values.get("interest_lifecycle", 0) or any(
        key.startswith("interest_lifecycle.")
        for key in saved["model_state_dict"]
    ):
        raise ValueError(
            "Checkpoint has lifecycle injection. Train main.py baseline first."
        )
    if (
        values.get("dataset") != dataset
        or values.get("item_num") != len(data["smap"]) + 1
    ):
        raise ValueError(
            "Checkpoint dataset/catalog does not match requested dataset"
        )
    if values.get("catalog_signature") is not None and values[
        "catalog_signature"
    ] != catalog_signature(data):
        raise ValueError(
            "Checkpoint item-ID mapping differs from the supplied catalog"
        )
    # 正式服务器训练禁止把旧50/150用户的弱基线当作全量模型；历史快速实验可显式保留旧行为。
    if require_full_data and values.get("user_num") != len(data["train"]) + 1:
        raise ValueError(
            "Baseline was trained on a different/subset user "
            "population; train a full-data baseline first"
        )
    args = SimpleNamespace(**dict(values, device=device, interest_lifecycle=0))
    baseline = build_model(args)
    baseline.load_state_dict(saved["model_state_dict"], strict=True)
    return baseline.requires_grad_(False).eval(), args, saved


def load_score_fusion(path, device, data, dataset, baseline_checkpoint=None):
    """加载已冻结选择的融合检查点；迁移服务器时可重定向原基线文件路径。"""
    saved = load_checkpoint(path)
    required = {
        "head_state_dict",
        "alpha",
        "config",
        "baseline_checkpoint",
        "baseline_model_sha256",
    }
    if not isinstance(saved, dict) or not required <= saved.keys():
        raise ValueError("Expected train_score_fusion.py best.pt")
    baseline_path = baseline_checkpoint or saved["baseline_checkpoint"]
    baseline, args, _ = load_frozen_baseline(
        baseline_path, device, data, dataset
    )
    if shared_hash(baseline) != saved["baseline_model_sha256"]:
        raise ValueError(
            "Frozen baseline weights do not match fusion checkpoint"
        )
    if "args" in saved and saved["args"].get(
        "layer_norm_impl", "manual"
    ) != getattr(args, "layer_norm_impl", "manual"):
        raise ValueError(
            "Frozen baseline LayerNorm implementation "
            "differs from the fusion checkpoint"
        )
    head = LifecycleScoreHead(
        args.hidden_size, **head_kwargs(saved["config"])
    ).to(device)
    head.load_state_dict(saved["head_state_dict"], strict=True)
    model = FrozenScoreFusion(
        baseline, head, saved["config"]["confidence_gate"]
    ).eval()
    return model, args, saved
