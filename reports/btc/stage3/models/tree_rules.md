### M3_tree_A fold 2  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p0 (t=0.3333)
|--- st_dist_atr <= 3.2768
|   |--- class: 0.0
|--- st_dist_atr >  3.2768
|   |--- class: 1.0


### M3_tree_A fold 3  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p10 (t=0.3333)
|--- st_dist_atr <= 3.1919
|   |--- class: 0.0
|--- st_dist_atr >  3.1919
|   |--- class: 1.0


### M3_tree_B fold 3  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p0 (t=0.8000)
|--- rsi_minus_ma <= 8.4761
|   |--- class: 0.0
|--- rsi_minus_ma >  8.4761
|   |--- class: 0.0


### M4_tree_C fold 2  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p0 (t=-0.3098)
|--- di_diff_14 <= 6.6989
|   |--- value: [4.3966]
|--- di_diff_14 >  6.6989
|   |--- value: [1.0601]


### M4_tree_C fold 3  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p0 (t=-0.3098)
|--- prev_down_len <= 21.0000
|   |--- value: [5.2336]
|--- prev_down_len >  21.0000
|   |--- value: [0.7408]


### M7_rulefit_C fold 2  params={'rules': 5}
                                               rule      coef  support  importance
                     X0 > 20.73612 and X1 > 6.69888 -0.563673 0.529412    0.281348
X1 <= 7.20057 and X18 <= 92.0 and X4 <= -7.6741e-07  0.459909 0.117647    0.148178
                 X1 <= 7.20057 and X19 > -0.0116965  0.255047 0.294118    0.116211
                     X17 > 0.0218069 and X18 > 17.5 -0.168383 0.705882    0.076723
                                    X2 > -0.0486496  0.000115 0.235294    0.000049

### M7_rulefit_C fold 3  params={'rules': 5}
                                rule      coef  support  importance
      X17 > 0.0221968 and X18 > 21.0 -1.241721 0.666667    0.585353
X2 <= -0.0486496 and X7 <= 0.0101741 -0.211552 0.666667    0.099726
                     X17 > 0.0383675 -0.142990 0.625000    0.069225
       X16 > 3.50008 and X18 <= 21.0  0.071063 0.166667    0.026484
                    X17 <= 0.0383675  0.002797 0.375000    0.001354