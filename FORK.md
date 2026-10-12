# Fork: one-model UTKFace app

Fork of [shubham0204/Age-Gender_Estimation_TF-Android](https://github.com/shubham0204/Age-Gender_Estimation_TF-Android) (MIT).
The camera, gallery and Compose UI are kept; the two author models are replaced by one model with several heads.

## Model contract
Any `.tflite` placed in `app/src/main/assets/` is listed in the app. It must have a signature
(`serving_default`) with:

| name | shape | meaning |
|---|---|---|
| input `image` | `[1, H, W, 3]` float32 (or uint8) | RGB pixels 0..255, no scaling |
| output `age` | `[1, 1]` | years |
| output `gender` | `[1, 1]` | P(female) |
| output `race` | `[1, 5]` | White, Black, Asian, Indian, Others |
| output `face` | `[1, 1]` | P(this is a face) |

Missing outputs are skipped; input size is read from the file. Built-in ops only (no Flex).

## Face crop
Training images are UTKFace aligned chips. The app aligns the face the same way: a similarity transform
taking the two eyes (ML Kit landmarks) to their chip positions; the detector box is a fallback.
If ML Kit finds no face, the model runs on the central square, so the `face` head is visible.

## Files
- `app/src/main/java/.../FaceModel.kt` — inference by signature names
- `app/src/main/java/.../FaceAligner.kt` — eye-based crop
- `app/src/main/java/.../MainActivity.kt` — UI, camera, gallery
- `tools/check_model.py` — checks a `.tflite` against the contract
- `tools/make_stub.py` — random-weight model with the same contract, for testing the app
- `tools/build.sh [model.tflite ...]` — check, copy into assets, build `dist/*.apk` (machine paths in `tools/local.env`, not in git)
- `tools/fetch_kaggle_tflite.sh <kernel> <dir>` — download `.tflite` outputs of a Kaggle kernel

## Release build
`.github/workflows/build_apk.yml` (run by hand on the Actions tab) builds a signed release APK and publishes it
as a GitHub Release `v2.<run number>`. Signing uses the standard AGP properties `android.injected.signing.*`;
nothing about the key is in the repository. Repository secrets: `KEYSTORE_B64` (base64 of the keystore),
`KEYSTORE_PASSWORD`, `KEY_ALIAS`. `versionCode` = run number, so every build installs as an update.
