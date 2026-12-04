Review this backtest using the supplied packet. Diagnose weaknesses using training
evidence. Propose causal entry filters only. Do not invent numbers. Cite numeric packet paths
and copy their values exactly. Use plain descriptions in summary fields and put numerical
claims in evidence. The test split is sealed. Return only a JSON object matching the schema.
Use empty arrays when evidence does not support an item. The hour set uses UTC fill times.

## Response schema

```json
{
  "type": "object",
  "properties": {
    "weaknesses": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "summary": {
            "type": "string",
            "minLength": 1
          },
          "evidence": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "path": {
                  "type": "string"
                },
                "value": {
                  "type": "number"
                }
              },
              "required": [
                "path",
                "value"
              ],
              "additionalProperties": false
            },
            "minItems": 1
          }
        },
        "required": [
          "summary",
          "evidence"
        ],
        "additionalProperties": false
      }
    },
    "proposals": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "summary": {
            "type": "string",
            "minLength": 1
          },
          "evidence": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "path": {
                  "type": "string"
                },
                "value": {
                  "type": "number"
                }
              },
              "required": [
                "path",
                "value"
              ],
              "additionalProperties": false
            },
            "minItems": 1
          },
          "rule": {
            "oneOf": [
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "feature"
                  },
                  "feature": {
                    "enum": [
                      "volatility",
                      "relative_volume"
                    ]
                  },
                  "op": {
                    "enum": [
                      ">",
                      ">=",
                      "<",
                      "<=",
                      "=="
                    ]
                  },
                  "threshold": {
                    "type": "number"
                  }
                },
                "required": [
                  "kind",
                  "feature",
                  "op",
                  "threshold"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "hour_set"
                  },
                  "mode": {
                    "enum": [
                      "allow",
                      "skip"
                    ]
                  },
                  "hours": {
                    "type": "array",
                    "items": {
                      "type": "integer",
                      "minimum": 0,
                      "maximum": 23
                    },
                    "minItems": 1,
                    "uniqueItems": true
                  }
                },
                "required": [
                  "kind",
                  "mode",
                  "hours"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "side"
                  },
                  "mode": {
                    "enum": [
                      "allow",
                      "skip"
                    ]
                  },
                  "side": {
                    "enum": [
                      "long",
                      "short"
                    ]
                  }
                },
                "required": [
                  "kind",
                  "mode",
                  "side"
                ],
                "additionalProperties": false
              },
              {
                "type": "object",
                "properties": {
                  "kind": {
                    "const": "regime_flag"
                  },
                  "value": {
                    "type": "boolean"
                  }
                },
                "required": [
                  "kind",
                  "value"
                ],
                "additionalProperties": false
              }
            ]
          }
        },
        "required": [
          "summary",
          "evidence",
          "rule"
        ],
        "additionalProperties": false
      }
    }
  },
  "required": [
    "weaknesses",
    "proposals"
  ],
  "additionalProperties": false
}
```

## Evidence packet

```json
{
  "schema": "entry_filter_review_v1",
  "identity": {
    "card_sha256": "795d578b4a02a099c6818dd989933fccce9d78ad11e0c59bcc25ffee349dc9c8",
    "data_sha256": "3c5e8e1efc7a790c7bd445d3318c7cb94d8812e029f92fc1ab35226e5bd846e0",
    "initial_capital": 10000,
    "cost_config": {
      "brokerage_rate": 0.0,
      "exchange_charges_rate": 0.0,
      "transaction_tax_buy_rate": 0.0,
      "transaction_tax_sell_rate": 0.0,
      "gst_rate": 0.0,
      "stamp_duty_buy_rate": 0.0,
      "stamp_duty_sell_rate": 0.0,
      "fee_maker_rate": 0.0002,
      "fee_taker_rate": 0.0005,
      "slippage_mode": "pct",
      "slippage_value": 0.0001,
      "max_gap_share": 0.05,
      "periods_per_year": 8760
    },
    "synthetic": true
  },
  "bucket_edges": {
    "volatility": [
      0.00022450939701852866,
      0.00026536618391585884
    ],
    "relative_volume": [
      0.9355089672272755,
      1.064059143931041
    ]
  },
  "splits": {
    "train": {
      "fills": 3362,
      "net_pnl": -448.15034470249856,
      "profit_factor": 0.053901281188295,
      "mean_r": -0.21690697499185246,
      "mean_r_ci": {
        "iid": {
          "n": 3362,
          "mean": -0.21690697499185246,
          "ci_low": -0.22081099698812232,
          "ci_high": -0.21291301323523712,
          "prob_mean_gt_0": 0.0,
          "status": "ok"
        },
        "block": {
          "n": 3362,
          "mean": -0.21690697499185246,
          "ci_low": -0.22017980929001343,
          "ci_high": -0.21353223005313296,
          "prob_mean_gt_0": 0.0,
          "status": "ok",
          "block_len": 15
        },
        "verdict": "negative (CI below 0)"
      },
      "metrics": {
        "net_pnl": -448.15034470249856,
        "gross_pnl": 47.58386852703832,
        "total_costs": 495.7342132295376,
        "fees": 413.1118443579493,
        "funding_cost": null,
        "max_drawdown_depth": 448.213364623638,
        "max_drawdown_duration_bars": 13793,
        "sharpe": -236.99092559596286,
        "sortino": -87.06222433892299,
        "profit_factor": 0.053901281188295,
        "expectancy": -0.13329873429580563,
        "expectancy_r": -0.21690697499185246,
        "win_rate": 0.04640095181439619,
        "avg_win": 0.16366724431373944,
        "avg_loss": -0.1477487320073119,
        "longest_losing_streak": 82,
        "exposure_pct": 48.731884057971016,
        "n_trades": 3362,
        "expectancy_ci_95": {
          "lower": -0.13574305922794322,
          "upper": -0.13085237329580254
        },
        "expectancy_r_ci_95": {
          "lower": -0.2206746468261435,
          "upper": -0.21305861503285878
        },
        "profit_factor_ci_95": {
          "lower": 0.04526542726154128,
          "upper": 0.06275487840331093
        },
        "open_trades": [
          {
            "entry_time": "2025-07-28T23:00:00+00:00",
            "unrealised_pnl": -0.06301992111623048
          }
        ]
      },
      "r_decomposition": {
        "gross": 0.023106889141632538,
        "execution_cost": 0.24001386413348497,
        "funding_cost": null,
        "net": -0.21690697499185246
      },
      "breakdowns": {
        "hour_of_day": {
          "0": {
            "fills": 147,
            "mean_r": -0.2428759424116538,
            "net_pnl": -22.148600999400834
          },
          "1": {
            "fills": 133,
            "mean_r": -0.24128441364046999,
            "net_pnl": -19.61806899875787
          },
          "2": {
            "fills": 152,
            "mean_r": -0.2430767633036275,
            "net_pnl": -22.626120422397026
          },
          "3": {
            "fills": 135,
            "mean_r": -0.24147838671198166,
            "net_pnl": -19.855187852100656
          },
          "4": {
            "fills": 145,
            "mean_r": -0.23680430842431346,
            "net_pnl": -20.987848573161084
          },
          "5": {
            "fills": 144,
            "mean_r": -0.24015694158487014,
            "net_pnl": -21.00304083445646
          },
          "6": {
            "fills": 148,
            "mean_r": -0.24304935016712567,
            "net_pnl": -22.223946107977163
          },
          "7": {
            "fills": 150,
            "mean_r": -0.23570714964495934,
            "net_pnl": -21.625207598429757
          },
          "8": {
            "fills": 121,
            "mean_r": -0.24212529370651473,
            "net_pnl": -18.086200477592236
          },
          "9": {
            "fills": 146,
            "mean_r": -0.24310572721600338,
            "net_pnl": -21.85532802267394
          },
          "10": {
            "fills": 146,
            "mean_r": -0.24335520161438845,
            "net_pnl": -21.759405960835863
          },
          "11": {
            "fills": 155,
            "mean_r": -0.23583965685830985,
            "net_pnl": -22.57054701581398
          },
          "12": {
            "fills": 156,
            "mean_r": 0.2666986430251219,
            "net_pnl": 25.53209011294335
          },
          "13": {
            "fills": 145,
            "mean_r": -0.24465842029078852,
            "net_pnl": -21.63143264512637
          },
          "14": {
            "fills": 95,
            "mean_r": -0.24709774669535503,
            "net_pnl": -14.478148565416163
          },
          "15": {
            "fills": 101,
            "mean_r": -0.2341725221090956,
            "net_pnl": -14.647742697194708
          },
          "16": {
            "fills": 125,
            "mean_r": -0.24138783522721,
            "net_pnl": -18.56372087676157
          },
          "17": {
            "fills": 138,
            "mean_r": -0.23914242809875672,
            "net_pnl": -20.361522393189862
          },
          "18": {
            "fills": 141,
            "mean_r": -0.2376543608704051,
            "net_pnl": -20.60617724646143
          },
          "19": {
            "fills": 144,
            "mean_r": -0.2424530365070575,
            "net_pnl": -21.432828515741654
          },
          "20": {
            "fills": 156,
            "mean_r": -0.24257811035915347,
            "net_pnl": -23.570683789241286
          },
          "21": {
            "fills": 154,
            "mean_r": -0.23447470519477195,
            "net_pnl": -22.02986271150105
          },
          "22": {
            "fills": 133,
            "mean_r": -0.2373469511949036,
            "net_pnl": -19.610995706924538
          },
          "23": {
            "fills": 152,
            "mean_r": -0.2412232984119334,
            "net_pnl": -22.389816804286426
          }
        },
        "day_of_week": {
          "0": {
            "fills": 473,
            "mean_r": -0.2173505274506886,
            "net_pnl": -62.91522517911635
          },
          "1": {
            "fills": 466,
            "mean_r": -0.2144300276493148,
            "net_pnl": -61.26172980882358
          },
          "2": {
            "fills": 482,
            "mean_r": -0.21213417429609066,
            "net_pnl": -62.548949275153426
          },
          "3": {
            "fills": 514,
            "mean_r": -0.2270570263839284,
            "net_pnl": -71.75938212656607
          },
          "4": {
            "fills": 478,
            "mean_r": -0.21323750876027384,
            "net_pnl": -63.075261475632416
          },
          "5": {
            "fills": 472,
            "mean_r": -0.22040375102477167,
            "net_pnl": -64.41353079531547
          },
          "6": {
            "fills": 477,
            "mean_r": -0.21298946396371793,
            "net_pnl": -62.17626604189127
          }
        },
        "side": {
          "long": {
            "fills": 3362,
            "mean_r": -0.21690697499185246,
            "net_pnl": -448.15034470249856
          },
          "short": {
            "fills": 0,
            "mean_r": null,
            "net_pnl": 0.0
          }
        },
        "regime_flag": {
          "false": {
            "fills": 812,
            "mean_r": -0.20053045734574174,
            "net_pnl": -97.08560332289825
          },
          "true": {
            "fills": 2550,
            "mean_r": -0.22212177198347668,
            "net_pnl": -351.0647413796004
          }
        },
        "volatility": {
          "low": {
            "fills": 1121,
            "mean_r": -0.2158444780231744,
            "net_pnl": -165.95811497688015
          },
          "middle": {
            "fills": 1117,
            "mean_r": -0.21698673393225593,
            "net_pnl": -139.48760127247095
          },
          "high": {
            "fills": 1119,
            "mean_r": -0.21783861126564918,
            "net_pnl": -142.13261165314742
          },
          "unavailable": {
            "fills": 5,
            "mean_r": -0.22880045000760546,
            "net_pnl": -0.5720168000000083
          }
        },
        "relative_volume": {
          "low": {
            "fills": 1119,
            "mean_r": -0.21424940199615855,
            "net_pnl": -148.15741152154519
          },
          "middle": {
            "fills": 1119,
            "mean_r": -0.21937913439821863,
            "net_pnl": -151.01085124644172
          },
          "high": {
            "fills": 1119,
            "mean_r": -0.21703924526118124,
            "net_pnl": -148.41006513451168
          },
          "unavailable": {
            "fills": 5,
            "mean_r": -0.22880045000760546,
            "net_pnl": -0.5720168000000083
          }
        }
      }
    },
    "validation": {
      "fills": 1098,
      "net_pnl": -193.81868109477642,
      "profit_factor": 0.0454172027123304,
      "mean_r": -0.2193292024701282,
      "mean_r_ci": {
        "iid": {
          "n": 1098,
          "mean": -0.2193292024701282,
          "ci_low": -0.2253068184555304,
          "ci_high": -0.21296813354178568,
          "prob_mean_gt_0": 0.0,
          "status": "ok"
        },
        "block": {
          "n": 1098,
          "mean": -0.2193292024701282,
          "ci_low": -0.22491141500103165,
          "ci_high": -0.21356126501565023,
          "prob_mean_gt_0": 0.0,
          "status": "ok",
          "block_len": 11
        },
        "verdict": "negative (CI below 0)"
      },
      "metrics": {
        "net_pnl": -193.81868109477642,
        "gross_pnl": 18.29930588251696,
        "total_costs": 212.1179869772934,
        "fees": 176.76498914774507,
        "funding_cost": null,
        "max_drawdown_depth": 193.81868109477728,
        "max_drawdown_duration_bars": 4597,
        "sharpe": -272.8506416856242,
        "sortino": -88.5552575342033,
        "profit_factor": 0.0454172027123304,
        "expectancy": -0.17651974598795667,
        "expectancy_r": -0.2193292024701282,
        "win_rate": 0.040983606557377046,
        "avg_win": 0.2049226194528771,
        "avg_loss": -0.1928207017760265,
        "longest_losing_streak": 139,
        "exposure_pct": 47.73913043478261,
        "n_trades": 1098,
        "expectancy_ci_95": {
          "lower": -0.18136913238503038,
          "upper": -0.17134106830218648
        },
        "expectancy_r_ci_95": {
          "lower": -0.22536632032598594,
          "upper": -0.2129491793973078
        },
        "profit_factor_ci_95": {
          "lower": 0.03247951561568831,
          "upper": 0.05933637898198046
        },
        "open_trades": []
      },
      "r_decomposition": {
        "gross": 0.020683207454344432,
        "execution_cost": 0.2400124099244726,
        "funding_cost": null,
        "net": -0.2193292024701282
      },
      "breakdowns": {
        "hour_of_day": {
          "0": {
            "fills": 44,
            "mean_r": -0.23681647923225987,
            "net_pnl": -8.355904784651086
          },
          "1": {
            "fills": 45,
            "mean_r": -0.24103745845685348,
            "net_pnl": -8.720112528254086
          },
          "2": {
            "fills": 41,
            "mean_r": -0.23060132907596453,
            "net_pnl": -7.614431350865178
          },
          "3": {
            "fills": 51,
            "mean_r": -0.241859319880353,
            "net_pnl": -9.938146852042511
          },
          "4": {
            "fills": 49,
            "mean_r": -0.24066315908911345,
            "net_pnl": -9.484748912301212
          },
          "5": {
            "fills": 47,
            "mean_r": -0.24347469235080457,
            "net_pnl": -9.199660646943931
          },
          "6": {
            "fills": 47,
            "mean_r": -0.2408790131779805,
            "net_pnl": -9.137143926041372
          },
          "7": {
            "fills": 45,
            "mean_r": -0.23752597581598275,
            "net_pnl": -8.658536613246378
          },
          "8": {
            "fills": 48,
            "mean_r": -0.23577345697545868,
            "net_pnl": -9.07666534426223
          },
          "9": {
            "fills": 48,
            "mean_r": -0.2384732281705998,
            "net_pnl": -9.215503701990635
          },
          "10": {
            "fills": 43,
            "mean_r": -0.23258126215101205,
            "net_pnl": -8.052699585253432
          },
          "11": {
            "fills": 59,
            "mean_r": -0.24621457621167822,
            "net_pnl": -11.68760833554112
          },
          "12": {
            "fills": 45,
            "mean_r": 0.2543220229139237,
            "net_pnl": 9.221517875379469
          },
          "13": {
            "fills": 46,
            "mean_r": -0.23279839503439967,
            "net_pnl": -8.634895346132316
          },
          "14": {
            "fills": 42,
            "mean_r": -0.2451178594596224,
            "net_pnl": -8.275112328532812
          },
          "15": {
            "fills": 31,
            "mean_r": -0.227541304310734,
            "net_pnl": -5.612509685115139
          },
          "16": {
            "fills": 38,
            "mean_r": -0.2415654727868946,
            "net_pnl": -7.374562895797091
          },
          "17": {
            "fills": 42,
            "mean_r": -0.23992641505989298,
            "net_pnl": -8.143897732119711
          },
          "18": {
            "fills": 44,
            "mean_r": -0.24049915771078742,
            "net_pnl": -8.538403065313503
          },
          "19": {
            "fills": 44,
            "mean_r": -0.23552551483495401,
            "net_pnl": -8.325388737924822
          },
          "20": {
            "fills": 63,
            "mean_r": -0.24269100332067486,
            "net_pnl": -12.281722311977104
          },
          "21": {
            "fills": 36,
            "mean_r": -0.24177466869873449,
            "net_pnl": -7.037925810563209
          },
          "22": {
            "fills": 56,
            "mean_r": -0.24498274692465,
            "net_pnl": -11.024097396489232
          },
          "23": {
            "fills": 44,
            "mean_r": -0.24325424987541233,
            "net_pnl": -8.650521078797807
          }
        },
        "day_of_week": {
          "0": {
            "fills": 151,
            "mean_r": -0.2211234381827504,
            "net_pnl": -26.885863114408828
          },
          "1": {
            "fills": 152,
            "mean_r": -0.21180233762095788,
            "net_pnl": -25.897279975441208
          },
          "2": {
            "fills": 158,
            "mean_r": -0.2235788533755446,
            "net_pnl": -28.401670511493094
          },
          "3": {
            "fills": 164,
            "mean_r": -0.21236251214501942,
            "net_pnl": -28.00241143580941
          },
          "4": {
            "fills": 160,
            "mean_r": -0.22771047167171182,
            "net_pnl": -29.259304936892168
          },
          "5": {
            "fills": 163,
            "mean_r": -0.22054801124511086,
            "net_pnl": -29.00076927295926
          },
          "6": {
            "fills": 150,
            "mean_r": -0.2180263846844908,
            "net_pnl": -26.371381847772483
          }
        },
        "side": {
          "long": {
            "fills": 1098,
            "mean_r": -0.2193292024701282,
            "net_pnl": -193.81868109477642
          },
          "short": {
            "fills": 0,
            "mean_r": null,
            "net_pnl": 0.0
          }
        },
        "regime_flag": {
          "false": {
            "fills": 317,
            "mean_r": -0.22297668627178965,
            "net_pnl": -56.99653921076572
          },
          "true": {
            "fills": 781,
            "mean_r": -0.21784872569019642,
            "net_pnl": -136.82214188401073
          }
        },
        "volatility": {
          "low": {
            "fills": 861,
            "mean_r": -0.22000611363300568,
            "net_pnl": -152.33530896500838
          },
          "middle": {
            "fills": 75,
            "mean_r": -0.2107559314940603,
            "net_pnl": -13.092632621036964
          },
          "high": {
            "fills": 156,
            "mean_r": -0.2221235708227779,
            "net_pnl": -27.674797027221928
          },
          "unavailable": {
            "fills": 6,
            "mean_r": -0.15670476062916328,
            "net_pnl": -0.7159424815091514
          }
        },
        "relative_volume": {
          "low": {
            "fills": 378,
            "mean_r": -0.2198916067571606,
            "net_pnl": -66.83677562346807
          },
          "middle": {
            "fills": 370,
            "mean_r": -0.22023444344263818,
            "net_pnl": -65.45865724965647
          },
          "high": {
            "fills": 344,
            "mean_r": -0.21882983814082246,
            "net_pnl": -60.807305740142745
          },
          "unavailable": {
            "fills": 6,
            "mean_r": -0.15670476062916328,
            "net_pnl": -0.7159424815091514
          }
        }
      }
    }
  },
  "decision_tree_leaf": {
    "feature": "relative_volume",
    "op": "<=",
    "threshold": 0.8487246402558399,
    "weak_leaf": {
      "fills": 350,
      "mean_r": -0.22959625742793832,
      "net_pnl": -49.55965737142033
    },
    "other_leaf": {
      "fills": 3007,
      "mean_r": -0.21541022865739656,
      "net_pnl": -398.0186705310782
    }
  }
}
```
