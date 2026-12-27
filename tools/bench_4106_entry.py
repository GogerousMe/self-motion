"""Road180 only. Read existing conda environments and add fresh outputs."""
import argparse,csv,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    app = Path(sys.argv[0]).resolve()
    root = Path.cwd()
    if not (root/'experiments/registry.csv').is_file():
        raise SystemExit('cd /data/workspace/WYQ/mstd/code first')
    with zipfile.ZipFile(app) as z:
        cfg = json.loads(z.read('manifest.json'))
        cli = argparse.ArgumentParser()
        cli.add_argument('action',choices=['check','smoke','full','batch'])
        cli.add_argument('models',nargs='+',choices=list(cfg['models']))
        args = cli.parse_args()
        cache = root/'cache'/('bench4106_'+sha(app)[:16])
        cache.mkdir(parents=True,exist_ok=True)
        for name,h in cfg['payload'].items():
            if Path(name).name!=name:
                raise ValueError(name)
            p = cache/name
            if not p.exists():
                with p.open('xb') as f:
                    f.write(z.read(name))
            if sha(p)!=h:
                raise ValueError(p)
    def verify(files):
        for n,h in files.items():
            if sha(root/n)!=h:
                raise ValueError('Wrong file: '+n)
    verify(cfg['common'])
    os.environ.pop('PYTHONPATH',None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',
        TORCH_HOME=str(root/'compare/cache/torch'),HF_HOME=str(root/'compare/cache/hf'),PYTHONNOUSERSITE='1')
    failures = []
    for name in args.models:
        try:
            info = cfg['models'][name]
            verify(info['required'])
            env = root/'compare/envs'/('road49_'+info['group'])
            if not (env/'conda-meta/history').is_file():
                raise FileNotFoundError(env)
            cmd = [os.environ.get('CONDA_EXE') or 'conda','run','--no-capture-output','-p',str(env),'python','-B','-u']
            subprocess.run(cmd+['-c','import numpy,cv2; '+info['probe']],check=True)
            print('CHECK OK',name,flush=True)
            if args.action=='check':
                continue
            for mode in (['smoke','full'] if args.action=='batch' else [args.action]):
                sub = cmd+[str(cache/info['runner']),mode]
                if name!='mapanything':
                    sub += [name,'--depth',cfg['depth']]
                print('START',name,mode,flush=True)
                output = None
                with subprocess.Popen(sub,stdout=subprocess.PIPE,text=True) as proc:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                        if line.startswith('RETURN '):
                            output = Path(line[7:].strip())
                    if proc.wait()!=0 or output is None:
                        raise RuntimeError('missing completed return')
                report = json.loads((output/'artifact.json').read_text())
                if report['status']!='completed' or output.parent.resolve()!=root/'exports':
                    raise ValueError(output)
                with (output/'continuous.csv').open() as f:
                    rows = list(csv.DictReader(f))
                valid = sum(row['valid']=='True' for row in rows)
                expected = 13 if mode=='smoke' else 2269
                print('VALID',name,mode,valid,'/',expected,flush=True)
                if len(rows)!=expected or (mode=='smoke' and valid!=13) or not valid:
                    raise ValueError('inspect coverage before continuing')
        except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
            failures.append(name)
            print('FAILED',name,exc,flush=True)
    if failures:
        raise SystemExit('Retry only failed models: '+' '.join(failures))

if __name__=='__main__':
    main()
