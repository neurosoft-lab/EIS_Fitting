from pathlib import Path
import os
import sys
import multiprocessing
import traceback

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

def check_runtime(mode):
    import inspect
    import numpy, pandas, matplotlib, tkinter
    from scipy.optimize import least_squares
    if mode=='legacy' and 'callback' not in inspect.signature(least_squares).parameters:
        raise RuntimeError('SciPy 1.16 or later is required. See 03_Bin/README.md.')

if __name__ == '__main__':
    multiprocessing.freeze_support()
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / '03_Bin' / 'src'))
    try:
        args = sys.argv[1:]
        mode = args[0] if args and args[0] in ('v2', 'replay') else 'legacy'
        if args and args[0]=='--check':
            check_runtime(args[1] if len(args)>1 else 'legacy')
            sys.exit(0)
        check_runtime(mode)
        if mode=='v2':
            if len(args)>1:
                from eis_fitting.v2.cli import main
                main(root,args[1:])
            else:
                from eis_fitting.v2.desktop import main
                main(root)
        elif mode=='replay':
            from eis_fitting.paper_replay import main
            main(root,args[1:])
        elif args:
            from eis_fitting.cli import main
            main(root)
        else:
            from eis_fitting.desktop import main
            main(root)
    except Exception:
        error = traceback.format_exc()
        if args and args!=['v2']:
            print(error, file=sys.stderr)
        else:
            import tkinter as tk
            from tkinter import messagebox
            win = tk.Tk()
            win.withdraw()
            messagebox.showerror('EIS Fitting', error[-2500:])
            win.destroy()
        sys.exit(1)
