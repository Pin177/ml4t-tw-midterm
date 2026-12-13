### P3_tree_A fold 1  params={'depth': 4, 'leaf': 0.02, 'nodes': 8, 'ccp_pct': 25}  threshold=p70 (t=0.3415)  train events=794
|--- rv_20 <= 0.7974
|   |--- r2_60 <= 0.0240
|   |   |--- rsi_minus_ma <= 12.3711
|   |   |   |--- flips_120 <= 4.5000
|   |   |   |   |--- class: 1.0
|   |   |   |--- flips_120 >  4.5000
|   |   |   |   |--- class: 0.0
|   |   |--- rsi_minus_ma >  12.3711
|   |   |   |--- class: 0.0
|   |--- r2_60 >  0.0240
|   |   |--- class: 0.0
|--- rv_20 >  0.7974
|   |--- class: 1.0


### P3_tree_A fold 2  params={'depth': 2, 'leaf': 0.1, 'nodes': 4, 'ccp_pct': 0}  threshold=p70 (t=0.3466)  train events=1070
|--- breadth_ad_20 <= 0.0416
|   |--- breadth_ad_20 <= 0.0075
|   |   |--- class: 0.0
|   |--- breadth_ad_20 >  0.0075
|   |   |--- class: 0.0
|--- breadth_ad_20 >  0.0416
|   |--- class: 0.0


### P3_tree_A fold 3  params={'depth': 4, 'leaf': 0.02, 'nodes': 16, 'ccp_pct': 0}  threshold=p70 (t=0.4078)  train events=1364
|--- rv_20 <= 0.7600
|   |--- prev_down_depth <= -0.2294
|   |   |--- rs_mkt_20 <= -0.0578
|   |   |   |--- mkt_vol_20 <= 0.1725
|   |   |   |   |--- class: 0.0
|   |   |   |--- mkt_vol_20 >  0.1725
|   |   |   |   |--- class: 1.0
|   |   |--- rs_mkt_20 >  -0.0578
|   |   |   |--- rs_mkt_20 <= 0.1221
|   |   |   |   |--- class: 0.0
|   |   |   |--- rs_mkt_20 >  0.1221
|   |   |   |   |--- class: 0.0
|   |--- prev_down_depth >  -0.2294
|   |   |--- breadth_ma50 <= 0.7863
|   |   |   |--- bb_width_rel <= 0.6531
|   |   |   |   |--- class: 1.0
|   |   |   |--- bb_width_rel >  0.6531
|   |   |   |   |--- class: 0.0
|   |   |--- breadth_ma50 >  0.7863
|   |   |   |--- prev_trade_ret <= -0.0543
|   |   |   |   |--- class: 0.0
|   |   |   |--- prev_trade_ret >  -0.0543
|   |   |   |   |--- class: 0.0
|--- rv_20 >  0.7600
|   |--- class: 1.0


### P3_tree_B fold 1  params={'depth': 3, 'leaf': 0.05, 'nodes': 4, 'ccp_pct': 50}  threshold=p70 (t=0.8686)  train events=794
|--- prev_down_len <= 28.5000
|   |--- class: 0.0
|--- prev_down_len >  28.5000
|   |--- class: 0.0


### P3_tree_B fold 2  params={'depth': 3, 'leaf': 0.05, 'nodes': 4, 'ccp_pct': 50}  threshold=p60 (t=0.8686)  train events=1070
|--- signal_bar_ret <= 0.0081
|   |--- class: 0.0
|--- signal_bar_ret >  0.0081
|   |--- prev_down_len <= 28.5000
|   |   |--- class: 0.0
|   |--- prev_down_len >  28.5000
|   |   |--- bb_width_rel <= 0.6947
|   |   |   |--- class: 0.0
|   |   |--- bb_width_rel >  0.6947
|   |   |   |--- class: 0.0


### P3_tree_B fold 3  params={'depth': 4, 'leaf': 0.02, 'nodes': 16, 'ccp_pct': 0}  threshold=p70 (t=0.8910)  train events=1364
|--- prev_down_len <= 27.5000
|   |--- signal_bar_ret <= 0.0056
|   |   |--- class: 0.0
|   |--- signal_bar_ret >  0.0056
|   |   |--- breadth_ma50 <= 0.8275
|   |   |   |--- rs_mkt_60 <= 0.2024
|   |   |   |   |--- class: 0.0
|   |   |   |--- rs_mkt_60 >  0.2024
|   |   |   |   |--- class: 0.0
|   |   |--- breadth_ma50 >  0.8275
|   |   |   |--- class: 0.0
|--- prev_down_len >  27.5000
|   |--- vol_trend_20_60 <= 0.6907
|   |   |--- class: 0.0
|   |--- vol_trend_20_60 >  0.6907
|   |   |--- adx_14 <= 31.4284
|   |   |   |--- ret_5 <= 0.1431
|   |   |   |   |--- class: 0.0
|   |   |   |--- ret_5 >  0.1431
|   |   |   |   |--- class: 0.0
|   |   |--- adx_14 >  31.4284
|   |   |   |--- mkt_vol_20 <= 0.3300
|   |   |   |   |--- class: 0.0
|   |   |   |--- mkt_vol_20 >  0.3300
|   |   |   |   |--- class: 0.0


### P4_tree_C fold 1  params={'depth': 2, 'leaf': 0.02, 'nodes': 4, 'ccp_pct': 0}  threshold=zero (t=0.0000)  train events=794
|--- rv_20 <= 0.7974
|   |--- breadth_ma50 <= 0.1265
|   |   |--- value: [-0.6417]
|   |--- breadth_ma50 >  0.1265
|   |   |--- value: [-0.1434]
|--- rv_20 >  0.7974
|   |--- value: [0.9331]


### P4_tree_C fold 2  params={'depth': 4, 'leaf': 0.05, 'nodes': 8, 'ccp_pct': 0}  threshold=zero (t=0.0000)  train events=1070
|--- breadth_ma50 <= 0.1056
|   |--- value: [-0.5583]
|--- breadth_ma50 >  0.1056
|   |--- hmm_p_high <= 0.7280
|   |   |--- breadth_ma50 <= 0.7878
|   |   |   |--- mkt_ret_20 <= 0.0582
|   |   |   |   |--- value: [-0.0929]
|   |   |   |--- mkt_ret_20 >  0.0582
|   |   |   |   |--- value: [-0.4357]
|   |   |--- breadth_ma50 >  0.7878
|   |   |   |--- value: [-0.7073]
|   |--- hmm_p_high >  0.7280
|   |   |--- dist_ma200 <= -0.1340
|   |   |   |--- value: [0.3972]
|   |   |--- dist_ma200 >  -0.1340
|   |   |   |--- adx_14 <= 20.9905
|   |   |   |   |--- value: [0.1200]
|   |   |   |--- adx_14 >  20.9905
|   |   |   |   |--- value: [-0.4301]


### P4_tree_C fold 3  params={'depth': 4, 'leaf': 0.05, 'nodes': 8, 'ccp_pct': 25}  threshold=p70 (t=-0.1372)  train events=1364
|--- ret_20 <= -0.0082
|   |--- value: [0.0524]
|--- ret_20 >  -0.0082
|   |--- prev_down_len <= 25.5000
|   |   |--- adx_14 <= 23.5527
|   |   |   |--- atr_ratio_10_50 <= 1.0253
|   |   |   |   |--- value: [0.1306]
|   |   |   |--- atr_ratio_10_50 >  1.0253
|   |   |   |   |--- value: [-0.2120]
|   |   |--- adx_14 >  23.5527
|   |   |   |--- value: [-0.4562]
|   |--- prev_down_len >  25.5000
|   |   |--- mkt_vol_20 <= 0.1640
|   |   |   |--- atr_ratio_10_50 <= 1.0139
|   |   |   |   |--- value: [-0.4973]
|   |   |   |--- atr_ratio_10_50 >  1.0139
|   |   |   |   |--- value: [-0.1076]
|   |   |--- mkt_vol_20 >  0.1640
|   |   |   |--- value: [-0.1205]


### P7_rulefit_C fold 1  params={'rules': 10}
                                                                                                                                      rule      coef  support  importance
                                                                                                             X11 <= 0.5 and X38 > 0.199228  0.208767 0.511335    0.104357
                                                                                      X26 > 0.750281 and X38 > 0.199523 and X40 > 0.162944  0.066767 0.386650    0.032514
X20 > 0.0245461 and X22 <= 0.189263 and X23 <= -0.0075378 and X24 > 0.131223 and X25 <= -0.041845 and X33 <= -0.127617 and X9 > -0.0473908 -0.060204 0.353904    0.028789
                                                                                    X20 > 0.0507096 and X33 > -0.638695 and X9 > -0.139794 -0.080522 0.852645    0.028542
                                                                                                             X13 > 0.5 and X38 > 0.0796994  0.043135 0.243073    0.018502
                                                                                                        X19 <= 0.161192 and X30 > 0.856862  0.036471 0.426952    0.018040
                        X2 > -0.000203577 and X27 <= 2.07955 and X28 <= 0.812022 and X28 > 0.152711 and X29 <= 2.41706 and X33 > -0.633227 -0.025468 0.677582    0.011904
                         X1 > 5.73196 and X19 <= 0.471689 and X2 > -0.000203577 and X28 <= 0.759999 and X30 > 0.964782 and X36 <= 0.139503 -0.002191 0.269521    0.000972

### P7_rulefit_C fold 2  params={'rules': 10}
                                                                      rule      coef  support  importance
                      X0 > 21.4326 and X33 > -0.522569 and X9 > -0.0588274 -0.056822 0.327103    0.026658
X33 <= -0.228652 and X38 <= 0.712544 and X4 <= 18.9144 and X9 > -0.0573322 -0.049654 0.258879    0.021750
                                                 X14 <= 0.5 and X32 > 15.5 -0.036091 0.680374    0.016831
                                         X20 > 0.0144217 and X3 > 54.03235 -0.030398 0.771963    0.012754
                    X27 > 0.470061 and X28 <= 0.824729 and X34 > 0.0219314 -0.024385 0.585047    0.012015
                                                                       X11 -0.013736 1.000000    0.006864
                   X24 > 0.0759068 and X38 > 0.122153 and X8 <= -0.0317724  0.012893 0.526168    0.006438
                                         X32 <= 31.5 and X37 <= 0.00939721  0.012112 0.193458    0.004784
                                                            X19 > 0.155125 -0.000079 0.443925    0.000039

### P7_rulefit_C fold 3  params={'rules': 10}
                                                                                            rule      coef  support  importance
                      X2 > -0.000206552 and X28 <= 0.7532 and X33 <= -0.2294 and X36 > 0.0217055 -0.122448 0.299120    0.056066
                          X14 <= 0.5 and X15 <= 0.992265 and X2 > -0.000190251 and X38 > 0.18105 -0.070000 0.699413    0.032096
                                                                  X20 > 0.0147352 and X32 > 21.5 -0.056137 0.585044    0.027660
X18 > -0.0141185 and X2 > -0.000146987 and X22 > -0.39231 and X3 > 52.24298 and X34 > 0.00309305 -0.023891 0.701613    0.010932
                                                                 X0 > 13.95044 and X3 > 57.36943 -0.022024 0.569648    0.010905
                                                                                X37 > -0.0025654 -0.017052 0.766129    0.007218
                                                                                 X37 > 0.0354957 -0.008416 0.432551    0.004169
                                                                                X37 <= 0.0354957  0.000799 0.567449    0.000396