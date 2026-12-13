### M3_tree_A fold 1  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p50 (t=0.3170)
|--- rsi_minus_ma <= 7.7055
|   |--- class: 0.0
|--- rsi_minus_ma >  7.7055
|   |--- adx_14 <= 24.7906
|   |   |--- class: 1.0
|   |--- adx_14 >  24.7906
|   |   |--- class: 0.0


### M3_tree_A fold 2  params={'depth': 2, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p70 (t=0.6078)
|--- rsi_minus_ma <= 7.7055
|   |--- class: 0.0
|--- rsi_minus_ma >  7.7055
|   |--- rsi_minus_ma <= 8.7520
|   |   |--- class: 1.0
|   |--- rsi_minus_ma >  8.7520
|   |   |--- class: 0.0


### M3_tree_A fold 3  params={'depth': 1, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p70 (t=0.4200)
|--- rsi_minus_ma <= 16.2039
|   |--- class: 0.0
|--- rsi_minus_ma >  16.2039
|   |--- class: 1.0


### M3_tree_B fold 1  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p40 (t=0.7333)
|--- rsi_minus_ma <= 7.7055
|   |--- class: 1.0
|--- rsi_minus_ma >  7.7055
|   |--- di_diff_14 <= 3.7403
|   |   |--- class: 0.0
|   |--- di_diff_14 >  3.7403
|   |   |--- class: 0.0


### M3_tree_B fold 2  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p50 (t=1.0000)
|--- rsi_minus_ma <= 7.7055
|   |--- class: 1.0
|--- rsi_minus_ma >  7.7055
|   |--- di_diff_14 <= 3.3857
|   |   |--- class: 0.0
|   |--- di_diff_14 >  3.3857
|   |   |--- class: 0.0


### M3_tree_B fold 3  params={'depth': 3, 'leaf': 5, 'nodes': 4, 'ccp_pct': 0}  threshold=p50 (t=0.9459)
|--- rsi_minus_ma <= 9.2071
|   |--- prev_trade_ret <= -0.0166
|   |   |--- class: 0.0
|   |--- prev_trade_ret >  -0.0166
|   |   |--- prev_trade_ret <= 0.0625
|   |   |   |--- class: 1.0
|   |   |--- prev_trade_ret >  0.0625
|   |   |   |--- class: 0.0
|--- rsi_minus_ma >  9.2071
|   |--- class: 0.0


### M4_tree_C fold 1  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p70 (t=0.2003)
|--- rsi_minus_ma <= 7.7055
|   |--- value: [-0.7539]
|--- rsi_minus_ma >  7.7055
|   |--- adx_14 <= 26.1429
|   |   |--- value: [0.3590]
|   |--- adx_14 >  26.1429
|   |   |--- value: [-0.6092]


### M4_tree_C fold 2  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p50 (t=0.1633)
|--- rsi_minus_ma <= 7.7055
|   |--- value: [-0.7539]
|--- rsi_minus_ma >  7.7055
|   |--- st_dist_atr <= 3.1321
|   |   |--- value: [0.6278]
|   |--- st_dist_atr >  3.1321
|   |   |--- value: [-0.1870]


### M4_tree_C fold 3  params={'depth': 2, 'leaf': 8, 'nodes': 4, 'ccp_pct': 0}  threshold=p60 (t=0.2003)
|--- st_dist_atr <= 3.0135
|   |--- value: [0.5939]
|--- st_dist_atr >  3.0135
|   |--- st_dist_atr <= 3.6364
|   |   |--- value: [-0.3686]
|   |--- st_dist_atr >  3.6364
|   |   |--- value: [0.3167]


### M7_rulefit_C fold 1  params={'rules': 10}
                                                                                            rule      coef  support  importance
                                                                 X5 > -3.17405e-05 and X7 <= 0.5 -0.458290 0.717391    0.206353
                                                                     X0 > 21.56757 and X9 <= 0.5 -0.372741 0.304348    0.171509
X11 <= 0.120249 and X12 <= 57.96949 and X14 <= 3.31048 and X15 <= 0.0219751 and X17 <= 0.0404305  0.340495 0.130435    0.114672
                                           X14 <= 3.67209 and X14 > 3.11742 and X17 <= 0.0951712 -0.167796 0.478261    0.083818
                                         X14 <= 3.71794 and X3 <= 0.062771 and X5 > -3.17405e-05 -0.152569 0.695652    0.070202
                                            X0 <= 24.64105 and X13 <= 13.34332 and X13 > 7.75235  0.098629 0.369565    0.047607
                                                            X15 <= 0.0219765 and X3 <= 0.0336372  0.093262 0.586957    0.045920
                                                                    X13 <= 9.68784 and X7 <= 0.5 -0.088749 0.304348    0.040836
                                                X13 > 9.12986 and X15 <= 0.0207768 and X6 <= 0.5  0.050225 0.369565    0.024243
                                          X14 <= 3.49039 and X14 > 2.98919 and X5 > -3.17405e-05 -0.043255 0.456522    0.021546

### M7_rulefit_C fold 2  params={'rules': 10}
                                                      rule      coef  support  importance
                       X14 > 3.01352 and X5 > -0.000190251 -0.254917 0.816667    0.098637
     X14 <= 3.49528 and X2 <= 0.0311185 and X3 <= 0.062771 -0.167068 0.550000    0.083115
X4 > -0.0759092 and X5 <= 0.00168917 and X5 > -3.10932e-05 -0.194571 0.800000    0.077829
                     X15 <= 0.012638 and X17 <= -0.0143946  0.125709 0.200000    0.050284
                       X11 > 2.28074e-06 and X13 > 7.70552  0.103560 0.700000    0.047457
        X16 > 7.5 and X3 > 0.00954774 and X5 > 3.87891e-05 -0.099634 0.333333    0.046968
                       X2 <= 0.0311185 and X3 <= 0.0563514 -0.097634 0.733333    0.043175
                              X0 <= 24.64105 and X6 <= 0.5  0.063926 0.383333    0.031081
                                   X7 <= 0.5 and X9 <= 0.5 -0.043038 0.766667    0.018203
                    X17 <= -0.015044 and X5 <= 0.000221396  0.038457 0.266667    0.017007

### M7_rulefit_C fold 3  params={'rules': 5}
                                                                                             rule      coef  support  importance
                          X0 > 11.09255 and X14 <= 3.68102 and X14 > 3.01352 and X17 > -0.0870598 -0.362075 0.600000    0.177380
                                                                  X0 <= 26.1429 and X13 > 7.70552  0.095326 0.613333    0.046422
X11 > 0.00337429 and X13 <= 19.46085 and X14 <= 3.49593 and X3 <= 0.0510328 and X5 > -3.17405e-05 -0.040430 0.360000    0.019406
                                              X11 <= 0.178125 and X16 > 7.5 and X5 > -4.15806e-05 -0.014967 0.693333    0.006901
                                               X13 <= 9.63507 and X5 > -3.17405e-05 and X7 <= 0.5 -0.012451 0.240000    0.005318