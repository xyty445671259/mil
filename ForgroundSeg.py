# 运行一个模型

from mpAI.loader import ModelLoader, LoaderOption
from mpAI.common import *
from MyUtils import *

class ModelRunner:
    def __init__(self, model_src, version=None, strict_ancestor_alg=False):
        self.model_src = model_src
        self.version = version

        opt = LoaderOption()
        opt.strict_ancestor_alg = strict_ancestor_alg
        self.opt = opt

        self._ctx = None
        self.model = None

    def __enter__(self):
        self._ctx = ModelLoader(
            self.model_src,
            version=self.version,
            opt=self.opt
        ).get_infer()
        self.model = self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._ctx is not None:
            self._ctx.__exit__(exc_type, exc_val, exc_tb)
        self.model = None
        self._ctx = None

    def infer(self, mpimage, annotation=None, param=None):
        if self.model is None:
            raise RuntimeError("ModelRunner is not initialized. Use with ModelRunner(...)")

        if annotation is None:
            annotation = [{'ancestor_alg': '__wholeimage__'}]
        if param is None:
            param = {}

        return self.model(mpimage.preload(), annotation, param)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model_src')
    parser.add_argument('img')
    parser.add_argument('--version', default=None)
    parser.add_argument('--Annotation', default='')
    parser.add_argument('--mpp', default=None, type=float)
    parser.add_argument('--roi', default=None, nargs='*')
    parser.add_argument('--outpath', default='')
    parser.add_argument('--strict_ancestor_alg', action='store_true')
    parser.add_argument('--inf', action='store_true')
    args = parser.parse_args()

    Image = MpImage(args.img)

    Param = {}
    Annotation = [{'ancestor_alg': '__wholeimage__'}]

    if args.Annotation:
        Annotation = json_load(args.Annotation)
        if isinstance(Annotation, dict):
            if 'param' in Annotation:
                Param = Annotation['param']
            if 'data' in Annotation:
                Annotation = Annotation['data']
            if 'oup' in Annotation:
                Ann = []
                for shapes in Annotation['oup']:
                    Ann.append({'ancestor_alg': '__wholeimage__', 'shapes': shapes})
                Annotation = Ann

    if args.roi:
        assert len(args.roi) % 4 == 0
        roi = [args.roi[i*4:(i+1)*4] for i in range(len(args.roi)//4)]
        Annotation[0]['roi'] = roi

    if args.mpp:
        Param['mpp'] = args.mpp

    round = 999999 if args.inf else 1

    with ModelRunner(
        args.model_src,
        version=args.version,
        strict_ancestor_alg=args.strict_ancestor_alg
    ) as runner:

        for _ in range(round):
            tm = Timer()
            oup = runner.infer(Image, Annotation, Param)
            tm.toc('alg elapsed')

    Image.close()

    if args.outpath:
        json_dump({'inp': Annotation, 'oup': oup},
                  args.outpath, indent=1, cls=NumpyEncoder)