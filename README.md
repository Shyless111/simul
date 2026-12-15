# Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation

**BriG-SiSLT** learns when to wait for more signing and when to emit a token. The READ policy uses the current decoder state. During training, Brier gain measures how much the complete video improves the prediction of the reference token.

- [Project page](https://anonymous.4open.science/w/simul-C07E/index.html)
- [Implementation and setup](code/README.md)
- [Streaming examples](https://anonymous.4open.science/w/simul-C07E/index.html#demos)
- [Interactive system replay](https://anonymous.4open.science/w/simul-C07E/index.html#system-demo)

The page reproduces Table 1 and Figure 3 from the manuscript. The examples replay recorded outputs in the browser. No camera access or inference service is required.

The pose encoder follows Uni-Sign (Li et al., 2025) and ST-GCN (Yan et al., 2018). Video credits and licenses appear with the examples. Dataset files, model weights and training logs are excluded.
