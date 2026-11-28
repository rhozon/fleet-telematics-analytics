# Labelling loop

1. **Interface.** Create a Label Studio project with `label_studio.xml`. Five behaviour classes match
   the public training set; the flags (drowsiness, blocked camera, no driver) start empty and are what a
   fleet's own images add.
2. **Pre-annotation.** `python -m fleet.cli camera` scores every image with the int8 model and writes
   the 25 images on which the model hesitates most (`1 - (p1 - p2)`, the margin between the two most
   likely classes) to `next_batch_example.json`, in Label Studio's task format with the model's guess as
   a prediction. Import that file; the annotator confirms or corrects instead of starting from zero.
3. **Uncertainty sampling.** Each round, label the most uncertain batch, retrain, rescore the pool.
   Images the model already gets right with a wide margin add little; the hesitant ones are where the
   decision boundary is.
4. **Split by driver.** Keep every image of one driver in the same split (train, validation or test).
   With a fleet the driver id comes from the shift log; the public set has none, so the code groups
   images by capture block (EXIF time) instead.
5. **Privacy.** Faces are personal data (LGPD in Brazil). Run inference on the device, send events and
   not images, and keep labelled images under an access-controlled retention policy.

Image paths in `next_batch_example.json` are relative to the data folder
(`FLEET_DATA/driver-behavior-mendeley`); point Label Studio's local storage there.
