# XOR Neural Network Lab

A Streamlit practical demonstrating why a single-layer perceptron cannot solve XOR and how an MLP learns XOR/parity.

## Run on Windows
Open PowerShell in this folder:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Project files
- `app.py`: Streamlit interface, comparison, 2D graphs and custom prediction
- `dataset.py`: XOR/parity truth table for 2–10 inputs
- `perceptron.py`: single-layer perceptron
- `mlp.py`: one-hidden-layer MLP with backpropagation and Adam

For more than two inputs, the 2D graphs show a slice where Input 1 and Input 2 vary and the remaining inputs are fixed at zero. Accuracy is calculated using the complete dataset.

For 3–10 inputs, the output is the parity extension of XOR: 1 when the number of ones is odd, otherwise 0.
