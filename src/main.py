"""Unified experiment entry: baseline or independent score fusion."""
import sys
import os


def main():
    if len(sys.argv)<2 or sys.argv[1] in ('-h','--help'):
        print('Usage: python src/main.py {baseline|fusion} [experiment arguments]')
        print('baseline: paper FMRec only; fusion: baseline then frozen-FMRec score fusion')
        print('Use baseline --help or fusion --help for options; --cuda_safe enables the local CUDA execution workaround.')
        return
    mode=sys.argv.pop(1)
    if '--cuda_safe' in sys.argv:
        sys.argv.remove('--cuda_safe')
        settings={'CUDA_LAUNCH_BLOCKING':'1','DISABLE_ADDMM_CUDA_LT':'1',
                  'CUDA_CACHE_DISABLE':'1','CUDA_MODULE_LOADING':'EAGER'}
        os.environ.update(settings)
        print('CUDA SAFE: '+str(settings),flush=True)
    if mode=='baseline':
        from server_train import main as run
    elif mode=='fusion':
        from server_score_fusion import main as run
    else:
        raise SystemExit('Expected baseline or fusion')
    run()


if __name__=='__main__':
    main()
