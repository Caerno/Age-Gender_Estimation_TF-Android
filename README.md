# Face age & gender on Android

An Android app that estimates age, gender and demographic group from a face photo or the camera, fully on the phone.
The model is my own: an EfficientNet-B0 fine-tuned on UTKFace with several heads in one `.tflite` file,
plus a "not a face" head so the app can say when there is no face to judge.

**Download:** [latest APK](https://github.com/Caerno/Age-Gender_Estimation_TF-Android/releases/latest)

## Model

| | |
|---|---|
| Backbone | EfficientNet-B0, fine-tuned end to end on Kaggle GPU |
| Heads | age (label-distribution learning), gender, demographic group (5 UTKFace groups), face / not a face |
| Training data | UTKFace, faces cropped the way the app crops them (detector box with rotation and eye-aligned chips mixed) |
| Size | 8.2 MB, TFLite fp16, built-in ops only |
| Test set | 3,557 held-out UTKFace faces |
| Age | mean absolute error 4.9 years |
| Gender | 94 % accuracy |
| Demographic group | 85 % accuracy |
| Not a face | AUROC 1.00 on the non-face test images |

Numbers are from the fp16 TFLite file that ships in the app, not from the training framework.

## App

- One multi-head model instead of separate age and gender models; any `.tflite` that follows the contract
  in [FORK.md](FORK.md) is picked up from `assets/` and can be switched in the app.
- Face crop matches training: the two eyes found by ML Kit are mapped to their positions in UTKFace chips;
  if no face is found, the model runs on the central square and the "not a face" head shows it.
- Camera series, automatic tuning, logs and saved sessions.
- Signed release APK built in GitHub Actions; see [FORK.md](FORK.md) for the build and the model contract.

## Credits

Started from [shubham0204/Age-Gender_Estimation_TF-Android](https://github.com/shubham0204/Age-Gender_Estimation_TF-Android)
(MIT): the camera, gallery and Compose UI come from there. The models, face alignment and release pipeline are new.
