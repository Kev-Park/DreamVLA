# Joints-to-SMPL fitting

Fit an SMPL body model to sequences of 3D joints using `fit_seq.py`.

## Inputs

- A joint trajectory array in the format expected by the selected joint category.
- An authorized neutral SMPL body model and the fitting-prior inputs.
- The included `smpl_models/neutral_smpl_mean_params.h5` initialization file.

The mean file contains 72 pose and 10 shape values. It initializes the first
frame; subsequent frames initialize from the previous fitted result. It is not
the SMPL body model.

Acquire body models from the [SMPL provider](https://smpl.is.tue.mpg.de/) under
its terms. Configure `SMPL_MODEL_DIR`, `GMM_MODEL_DIR`, and other required paths
in `src/config.py`. These defaults are relative to the `TrajGen` working directory.

## Environment and command

The optional fitter has its own environment specification:

```bash
cd TrajGen/visualize/joints2smpl
conda env create -f environment.yaml
conda activate fit3d
cd ../..
python visualize/joints2smpl/fit_seq.py --files test_motion.npy \
  --data_folder /path/to/joint_arrays --save_folder /path/to/fitted_sequences
```

Use the script's `--help` for joint-category, batch, iteration, and device options.
Only load trusted model/prior inputs. Retain their original licenses.

## Citation
If you find this project useful for your research, please consider citing:
```
@article{zuo2021sparsefusion,
  title={Sparsefusion: Dynamic human avatar modeling from sparse rgbd images},
  author={Zuo, Xinxin and Wang, Sen and Zheng, Jiangbin and Yu, Weiwei and Gong, Minglun and Yang, Ruigang and Cheng, Li},
  journal={IEEE Transactions on Multimedia},
  volume={23},
  pages={1617--1629},
  year={2021}
}
```

## References
We indicate if a function or script is borrowed externally inside each file. Here are some great resources we 
benefit:

- Shape/Pose prior and some functions are borrowed from [VIBE](https://github.com/mkocabas/VIBE).
- SMPL models and layer is from [SMPL-X model](https://github.com/vchoutas/smplx).
- Some functions are borrowed from [HMR-pytorch](https://github.com/MandyMo/pytorch_HMR).
