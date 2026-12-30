# Check: Hugging Face scores against the vLLM evaluation

| model | target | order | clips | Spearman | largest difference |
|---|---|---|---|---|---|
| base | tomato | orig | 164 | 0.9979 | 0.250 |
| base | tomato | reverse | 164 | 0.9978 | 0.375 |
| base | synthetic | orig | 190 | 0.9980 | 0.375 |
| base | synthetic | reverse | 190 | 0.9979 | 0.375 |
| real-s0 | tomato | orig | 164 | 0.9964 | 0.375 |
| real-s0 | tomato | reverse | 164 | 0.9979 | 0.750 |
| real-s0 | synthetic | orig | 190 | 0.9994 | 0.500 |
| real-s0 | synthetic | reverse | 190 | 0.9995 | 0.625 |
| real-s1 | tomato | orig | 164 | 0.9985 | 0.375 |
| real-s1 | tomato | reverse | 164 | 0.9982 | 0.625 |
| real-s1 | synthetic | orig | 190 | 0.9994 | 0.500 |
| real-s1 | synthetic | reverse | 190 | 0.9994 | 0.500 |
| real-s2 | tomato | orig | 164 | 0.9978 | 0.500 |
| real-s2 | tomato | reverse | 164 | 0.9980 | 0.500 |
| real-s2 | synthetic | orig | 190 | 0.9993 | 0.625 |
| real-s2 | synthetic | reverse | 190 | 0.9990 | 0.625 |
| shuffled-a | tomato | orig | 164 | 0.9979 | 0.375 |
| shuffled-a | tomato | reverse | 164 | 0.9978 | 0.500 |
| shuffled-a | synthetic | orig | 190 | 0.9989 | 0.500 |
| shuffled-a | synthetic | reverse | 190 | 0.9987 | 0.500 |
| shuffled-b | tomato | orig | 164 | 0.9972 | 0.375 |
| shuffled-b | tomato | reverse | 164 | 0.9972 | 0.625 |
| shuffled-b | synthetic | orig | 190 | 0.9983 | 0.375 |
| shuffled-b | synthetic | reverse | 190 | 0.9978 | 0.625 |

| model | target | reversal-paired AUC, Hugging Face | vLLM | difference |
|---|---|---|---|---|
| base | tomato | 0.649 | 0.649 | +0.001 |
| base | synthetic | 0.936 | 0.936 | +0.000 |
| real-s0 | tomato | 0.701 | 0.708 | -0.007 |
| real-s0 | synthetic | 0.970 | 0.970 | +0.000 |
| real-s1 | tomato | 0.692 | 0.693 | -0.001 |
| real-s1 | synthetic | 0.971 | 0.970 | +0.001 |
| real-s2 | tomato | 0.693 | 0.698 | -0.005 |
| real-s2 | synthetic | 0.971 | 0.970 | +0.001 |
| shuffled-a | tomato | 0.626 | 0.630 | -0.004 |
| shuffled-a | synthetic | 0.927 | 0.928 | -0.001 |
| shuffled-b | tomato | 0.652 | 0.655 | -0.003 |
| shuffled-b | synthetic | 0.927 | 0.928 | -0.000 |

**Check passed.**
