### For SKEL:

If you want to run an alignment to SMPL, you need to download the SMPL model. First, create an account on https://smpl.is.tue.mpg.de/. Then download this file: SMPL_python_v.1.1.0.zip from the download page and put it in `./deps/data/SMPL_python_v.1.1.0.zip`. And run:

```bash
cd ./deps/SKEL
python scripts/setup_smpl.py ./deps/data/SMPL_python_v.1.1.0.zip  
```

### For ait-viewer:

Follow [these instructions](https://github.com/vchoutas/smplx?tab=readme-ov-file#model-loading).
