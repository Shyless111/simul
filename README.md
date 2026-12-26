# BriG-SiSLT

**Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation**

[Project page](https://anonymous.4open.science/w/simul-C07E/index.html) · [Code and setup](code/README.md) · [Streaming demos](https://anonymous.4open.science/w/simul-C07E/index.html#demos) · [TODO](TODO.md)

## Overview

BriG-SiSLT translates sign language while the signer is still moving. At each step, it decides whether to read more video or commit the next token. During training, Brier gain measures how much the full video improves the next-token prediction over the observed prefix.

![BriG-SiSLT training framework](assets/paper/framework.png)

The [code guide](code/README.md) covers offline training, hybrid prefix adaptation, policy learning and streaming inference.

## Main results

![Table 1 from the paper comparing offline and simultaneous translation on CSL-Daily, PHOENIX2014T and How2Sign](assets/paper/main-results.png)

*Table 1 from the paper. AL denotes Average Lagging in milliseconds. † denotes average video duration and ♣ marks methods reimplemented with the same visual backbone.*
