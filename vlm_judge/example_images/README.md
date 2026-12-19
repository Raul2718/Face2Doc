# Calibration images

The calibration labels in `../examples/*.yaml` refer to the images below. The
images are documentized CelebA-HQ portraits and are not included in this
repository, because the CelebA-HQ terms do not allow redistribution. They can be
requested from raul.ismayilov@utwente.nl. Place the images here under these exact file names before running the judge. The judge
stops with an error if an image is missing.

Numbered files are named by their CelebA-HQ image index.

| Image | Used by | Label |
|---|---|---|
| `accept_1.png`, `accept_2.png`, `accept_3.png` | all three specialists | accept |
| `19130.png`, `28900.png` | gaze and expression | reject (Q3) |
| `24579.png` | gaze and expression | reject (Q1) |
| `15767.png` | makeup and appearance | reject (Q5) |
| `1658.png` | makeup and appearance | reject (Q5, Q6) |
| `15125.png` | makeup and appearance | reject (Q6, Q8) |
| `14319.png` | makeup and appearance | reject (Q5, Q7) |
| `3375.png` | artifacts and scene | reject (Q10) |
| `9707.png`, `2144.png` | artifacts and scene | reject (Q9) |
