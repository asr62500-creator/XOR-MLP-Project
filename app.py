import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataset import generate_xor_data
from perceptron import Perceptron
from mlp import MLP

st.set_page_config(page_title="XOR Neural Network Lab", page_icon="🧠", layout="wide")
st.title("🧠 XOR Neural Network Lab")
st.caption("See why a single-layer perceptron fails on XOR and how an MLP learns it.")

with st.sidebar:
    st.header("Experiment settings")
    n_inputs = st.slider("Number of inputs", 2, 10, 3)
    epochs = st.select_slider("MLP training epochs", [1000, 1500, 2000, 2500, 3000, 5000, 8000], value=2000)

X, Y = generate_xor_data(n_inputs)
hidden_size = min(256, max(8, 2 ** (n_inputs - 1)))

c1, c2, c3 = st.columns(3)
c1.metric("Input neurons", n_inputs)
c2.metric("Hidden neurons", hidden_size)
c3.metric("Dataset rows", len(X))

st.subheader("1. XOR truth table")
data = pd.DataFrame(X.astype(int), columns=[f"Input {i+1}" for i in range(n_inputs)])
data["Expected output"] = Y.ravel()
st.dataframe(data, use_container_width=True, height=230)

st.subheader("2. Train and compare")
if st.button("▶ Train both models", type="primary", use_container_width=True):
    with st.spinner("Training models..."):
        p = Perceptron(n_inputs).train(X, Y)
        m = MLP(n_inputs, hidden_size=hidden_size).train(X, Y, epochs=epochs)
        st.session_state["result"] = {
            "n": n_inputs, "epochs": epochs, "p": p, "m": m,
            "pp": p.predict(X).ravel(), "mp": m.predict(X).ravel()
        }
    st.success("Training finished.")

r = st.session_state.get("result")
if r and r["n"] == n_inputs and r["epochs"] == epochs:
    pp, mp = r["pp"], r["mp"]
    p_acc = np.mean(pp == Y.ravel()) * 100
    m_acc = np.mean(mp == Y.ravel()) * 100
    a, b = st.columns(2)
    a.metric("Perceptron accuracy", f"{p_acc:.1f}%")
    b.metric("MLP accuracy", f"{m_acc:.1f}%")

    st.subheader("3. Prediction comparison")
    result_df = pd.DataFrame({
        "Expected": Y.ravel(), "Perceptron": pp, "MLP": mp,
        "MLP correct": np.where(mp == Y.ravel(), "Yes", "No")
    })
    st.dataframe(result_df, use_container_width=True)
    st.download_button("Download results CSV", result_df.to_csv(index=False).encode(),
                       "xor_results.csv", "text/csv")

    st.subheader("4. Understand XOR using 2D graphs")
    if n_inputs > 2:
        st.info(
            "These are 2D slices of the models. Input 1 and Input 2 vary "
            "on the graph; Inputs 3 onward are fixed at 0. Accuracy above "
            "is still calculated using every input in the full dataset."
        )
    else:
        st.caption(
            "Each dot is one XOR input pair. The background shows the class "
            "predicted by the model. A straight boundary cannot separate XOR."
        )

    def plot_boundary(model, title, show_linear_reference=False):
        axis = np.linspace(-0.25, 1.25, 180)
        xx, yy = np.meshgrid(axis, axis)
        grid = np.zeros((xx.size, n_inputs))
        grid[:, 0] = xx.ravel()
        grid[:, 1] = yy.ravel()
        zz = model.predict(grid).reshape(xx.shape)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.contourf(
            xx, yy, zz,
            levels=[-0.5, 0.5, 1.5],
            cmap="coolwarm",
            alpha=0.22
        )

        # Plot the four XOR points when n_inputs=2.
        # For higher dimensions, show the slice where remaining inputs are zero.
        visible = (
            np.ones(len(X), dtype=bool)
            if n_inputs == 2
            else np.all(X[:, 2:] == 0, axis=1)
        )
        classes = Y.ravel()[visible]
        ax.scatter(
            X[visible, 0], X[visible, 1],
            c=classes, cmap="coolwarm",
            vmin=0, vmax=1,
            edgecolors="black", linewidths=1.4,
            s=150, zorder=3
        )

        for x_point, y_point, target in zip(
            X[visible, 0], X[visible, 1], classes
        ):
            ax.annotate(
                f"({int(x_point)}, {int(y_point)}) → {int(target)}",
                (x_point, y_point),
                xytext=(7, 8),
                textcoords="offset points",
                fontsize=9
            )

        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_xlabel("Input 1")
        ax.set_ylabel("Input 2")
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-0.25, 1.25)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.grid(alpha=0.25)
        ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()
        return fig

    graph1, graph2 = st.columns(2)

    with graph1:
        st.markdown("**A. Single-layer perceptron**")
        st.caption("One linear decision boundary")
        fig = plot_boundary(
            r["p"],
            "Perceptron: linear decision regions"
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.warning(
            "A single straight line cannot separate the two XOR output classes."
        )

    with graph2:
        st.markdown("**B. Multilayer perceptron (MLP)**")
        st.caption("Nonlinear decision regions learned through a hidden layer")
        fig = plot_boundary(
            r["m"],
            "MLP: learned nonlinear decision regions"
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.success(
            "The hidden layer lets the MLP form a nonlinear decision pattern."
        )

    if n_inputs == 2:
        st.markdown(
            "**How to read these graphs:** The four labeled dots are the "
            "actual XOR examples. Red and blue background regions represent "
            "the model's predicted classes. Compare where each model's "
            "background agrees with the dots."
        )

    st.subheader("5. MLP training loss")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(np.arange(1, len(r["m"].loss_history) + 1) * 100, r["m"].loss_history)
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy loss")
    ax.grid(alpha=0.25); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)

    st.subheader("6. Try your own inputs")
    with st.form("custom_prediction"):
        custom, cols = [], st.columns(min(n_inputs, 5))
        for i in range(n_inputs):
            with cols[i % len(cols)]:
                custom.append(st.selectbox(f"Input {i+1}", [0, 1], key=f"input_{n_inputs}_{i}"))
        submitted = st.form_submit_button("Predict with MLP")
    if submitted:
        predicted = int(r["m"].predict(np.array([custom], dtype=float))[0, 0])
        expected = int(sum(custom) % 2)
        x, y = st.columns(2)
        x.metric("MLP predicted output", predicted)
        y.metric("Expected XOR output", expected)
        if predicted == expected:
            st.success("Prediction matches the XOR rule.")
        else:
            st.warning("Prediction differs. Try more epochs.")
else:
    st.info("Choose settings and click Train both models to display the results and graphs.")

st.divider()
st.subheader("7. What this experiment demonstrates")
x, y = st.columns(2)
x.markdown("**Single-layer perceptron**\n\nUses a linear decision boundary. XOR is not linearly separable, so it cannot classify all four cases correctly.")
y.markdown("**Multilayer perceptron**\n\nA hidden layer and nonlinear activation let the network learn a nonlinear pattern. Backpropagation adjusts weights to reduce error.")
with st.expander("How backpropagation works"):
    st.markdown("1. Forward propagation calculates the output.\n2. Calculate the error.\n3. Backpropagation calculates weight gradients.\n4. Updates weights and biases.\n5. Repeat for the selected epochs.")
