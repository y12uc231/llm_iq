# Item response curves for language models

This small experiment asks how the probability of a correct answer varies with an assumed ability score. [The script](src/pipeline.py) fits three curves to synthetic observations labeled Model A, B and C. Each curve uses five built-in responses.

## Plot the example

Run these commands from the repository root in a Python environment with a graphical display.

```sh
python -m pip install numpy scipy matplotlib
python src/pipeline.py
```

The plot shows one fitted curve per model over ability values from −4 to 4. The [three-parameter logistic model](https://en.wikipedia.org/wiki/Item_response_theory) uses discrimination `a` to control steepness, difficulty `b` to locate the midpoint between the lower and upper limits, and guessing parameter `c` to set the lower limit.

![Reference image for the item response theory experiment](https://github.com/y12uc231/llm_iq/assets/5621640/ed5fc650-7771-4d7c-95b1-1aa047536ac9)

## Try other observations

Edit the arrays in the script or call `generate_irt_curves(models, data)` with one two-column NumPy array per model. A row such as `[0.8, 1]` means the supplied ability is 0.8 and the response is correct. Use 0 for an incorrect response. The script declares a `--data` argument but currently reads the in-memory examples only.

The example supplies ability values in advance. With only five observations per curve and an unconstrained optimizer, the fitted parameters can be unstable. Use the figure to explore the shape of the model and avoid interpreting it as an IQ ranking.

[MIT license](LICENSE)
