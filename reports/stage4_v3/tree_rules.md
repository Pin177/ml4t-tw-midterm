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
|--- moon_cos <= -0.0038
|   |--- dist_ma200 <= -0.1204
|   |   |--- class: 1.0
|   |--- dist_ma200 >  -0.1204
|   |   |--- class: 0.0
|--- moon_cos >  -0.0038
|   |--- signal_bar_ret <= 0.0214
|   |   |--- class: 0.0
|   |--- signal_bar_ret >  0.0214
|   |   |--- class: 0.0


### P3_tree_A fold 3  params={'depth': 4, 'leaf': 0.02, 'nodes': 16, 'ccp_pct': 50}  threshold=p70 (t=0.3563)  train events=1364
|--- rv_20 <= 0.7600
|   |--- prev_down_depth <= -0.2294
|   |   |--- rs_mkt_20 <= -0.0578
|   |   |   |--- class: 0.0
|   |   |--- rs_mkt_20 >  -0.0578
|   |   |   |--- class: 0.0
|   |--- prev_down_depth >  -0.2294
|   |   |--- breadth_ma50 <= 0.7863
|   |   |   |--- bb_width_rel <= 0.6531
|   |   |   |   |--- class: 1.0
|   |   |   |--- bb_width_rel >  0.6531
|   |   |   |   |--- class: 0.0
|   |   |--- breadth_ma50 >  0.7863
|   |   |   |--- class: 0.0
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
|   |   |   |--- moon_sin <= -0.8046
|   |   |   |   |--- class: 0.0
|   |   |   |--- moon_sin >  -0.8046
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
|   |   |   |--- moon_sin <= -0.8426
|   |   |   |   |--- value: [0.1034]
|   |   |   |--- moon_sin >  -0.8426
|   |   |   |   |--- value: [-0.1976]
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


### P4_tree_C fold 3  params={'depth': 4, 'leaf': 0.05, 'nodes': 8, 'ccp_pct': 50}  threshold=zero (t=0.0000)  train events=1364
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
|   |   |--- value: [-0.2886]


### P7_rulefit_C fold 1  params={'rules': 10}
                                                                                                                                      rule      coef  support  importance
                                                                                                             X11 <= 0.5 and X38 > 0.199228  0.235625 0.511335    0.117782
X20 > 0.0245461 and X22 <= 0.189263 and X23 <= -0.0075378 and X24 > 0.131223 and X25 <= -0.041845 and X33 <= -0.127617 and X9 > -0.0473908 -0.066892 0.353904    0.031986
                                                                X27 <= 2.07955 and X28 <= 0.812022 and X33 > -0.633227 and X43 > -0.987881 -0.090677 0.887909    0.028607
                                                                                                             X13 > 0.5 and X38 > 0.0796994  0.054890 0.243073    0.023544
                                                                                                       X20 > 0.0231139 and X28 <= 0.762208 -0.045254 0.877834    0.014820
                                                                                   X20 > 0.0374218 and X22 > -0.493618 and X42 > -0.995894 -0.012198 0.857683    0.004262
                                                                                      X0 > 15.84923 and X33 > -0.635399 and X9 > -0.145854 -0.001815 0.719144    0.000816

### P7_rulefit_C fold 2  params={'rules': 10}
                                                                                                 rule      coef  support  importance
                                                                  X43 > -0.738144 and X9 > -0.0576778 -0.105927 0.703738    0.048367
                                                 X0 > 21.4326 and X33 > -0.522569 and X9 > -0.0588274 -0.044633 0.327103    0.020940
                                               X24 > 0.0887148 and X36 > 0.0459944 and X8 > -0.168091 -0.034399 0.630841    0.016600
                                                                            X14 <= 0.5 and X32 > 15.5 -0.033365 0.680374    0.015559
                                                                   X28 <= 0.759999 and X42 > -0.92926 -0.037545 0.857944    0.013107
X14 <= 0.5 and X19 <= 0.363263 and X24 > 0.072031 and X28 <= 0.821253 and X29 > 0.51449 and X7 > 27.5 -0.026222 0.394393    0.012815
                           X26 > 0.602551 and X28 <= 0.824174 and X33 <= -0.172539 and X9 > -0.117047 -0.012192 0.510280    0.006095
                                                X24 > 0.0906893 and X29 > 1.17664 and X43 > -0.244724 -0.005808 0.392523    0.002836
                                                                    X20 > 0.0144217 and X3 > 54.03235 -0.003017 0.771963    0.001266

### P7_rulefit_C fold 3  params={'rules': 10}
                                                                                            rule      coef  support  importance
                      X2 > -0.000206552 and X28 <= 0.7532 and X33 <= -0.2294 and X36 > 0.0217055 -0.126612 0.299120    0.057972
                          X14 <= 0.5 and X15 <= 0.992265 and X2 > -0.000190251 and X38 > 0.18105 -0.079818 0.699413    0.036598
                                                                  X20 > 0.0147352 and X32 > 21.5 -0.063334 0.585044    0.031205
                                          X0 <= 48.50802 and X34 > 0.0185954 and X43 > -0.840473 -0.062434 0.530059    0.031160
X18 > -0.0141185 and X2 > -0.000146987 and X22 > -0.39231 and X3 > 52.24298 and X34 > 0.00309305 -0.030107 0.701613    0.013776
                                                                 X0 > 13.95044 and X3 > 57.36943 -0.020527 0.569648    0.010163
                                                                                X37 > -0.0025654 -0.023303 0.766129    0.009864
                                                             X22 <= 0.168288 and X22 > -0.124261 -0.012802 0.653226    0.006093
                                                              X37 > 0.033384 and X9 > -0.0647704 -0.009724 0.439883    0.004827
                                                              X22 > -0.446957 and X40 <= 0.15646 -0.000734 0.524194    0.000367