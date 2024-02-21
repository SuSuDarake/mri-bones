# Slices indices that need to be aligned by computing an offset

offset_infos_female = {
  "IF1461": [ # Female 25
    {
    "slices": [49,55], # Name of the slices to find the offset from
    "indices": [49,50], # Indices of the slices to find the offset from
    "span": [50, None] # Index range to apply the offset to. None to apply until the last mri slices
    },
    {
    "slices": [74,85],
    "indices": [69,70], 
    "span": [70, None]
    },
  ],
  "JKneu_": [ # Female 28
    {
    "slices": [79,80],
    "indices": [69,70], 
    "span": [70, None]
    }
  ],  
  # "EL1021": [ # Female 11 Thos slices indices do not correspond to an offset
  #   {
  #   "slices": [104,110],
  #   "indices": [84,85], 
  #   "span": [85, None]
  #   }
  # ],
  # "UA131142": [ # 46 # This subject looks good as it is. the centering method onarray is much better
  #   {
  #   "slices": [79, 85],
  #   "indices": [74,75], 
  #   "span": [75, 95]
  #   }
  # ],   
  # "PS129": [ # 38  # This subject looks good as it is.  
  #   {
  #   "slices": [29, 30],
  #   "indices": [29,30], 
  #   "span": [30, 45]
  #   }
  # ], 
    "MS1454": [ # 35
    {
    "slices": [54, 60],
    "indices": [54,55], 
    "span": [55, None]
    }
  ]
}

offset_infos_male = {
  "BE1481": [ # 1
    {
    "slices": [59,65], # Name of the slices to find the offset from
    "indices": [59,60], # Indices of the slices to find the offset from
     "span": [60, None]# Index range to apply the offset to. None to apply until the last mri slices
    },
    {
    "slices": [89,90],
    "indices": [84,85], 
    "span": [85, None]
    },
  ],
  # "GKF_DBneu_": [ #11
  #   {
  #   "slices": [64,70],
  #   "indices": [64,65], 
  #   "span": [65, None]
  #   },  
  #   {
  #   "slices": [59,65], # Name of the slices to find the offset from
  #   "indices": [59,60], # Indices of the slices to find the offset from
  #    "span": [60, None]# Index range to apply the offset to. None to apply until the last mri slices
  #   },
  #   {
  #   "slices": [89,90],
  #   "indices": [84,85], 
  #   "span": [85, None]
  #   },
  # ],
  "GKF_DBneu_": [
    {
    "slices": [64,70],
    "indices": [64,65], 
    "span": [65, None]
    },
    {
    "slices": [84,85],
    "indices": [79,80], 
    "span": [80, None]
    },
    {
    "slices": [54,60],
    "indices": [54,55], 
    "span": [55, None]
    },
    {
    "slices": [99,105],
    "indices": [84,85], 
    "span": [85, None]
    },
    {
    "slices": [110,111],
    "indices": [90,91], 
    "span": [91, None]
    },
    {
    "slices": [115,116],
    "indices": [95,96], 
    "span": [96, None]
    }
  ],
  "HB1460": [ # 19
    {
    "slices": [51, 52],
    "indices": [51,52], 
    "span": [52, None]
    },
    {
    "slices": [59, 65],
    "indices": [59,60], 
    "span": [60, None]
    },
    {
    "slices": [89, 120],
    "indices": [84, 85], 
    "span": [85, None]
    },
    {
    "slices": [139, 140],
    "indices": [104,105], 
    "span": [105, None]
    }
  ],   
  "TA1329": [ # 46
    {
    "slices": [59, 65],
    "indices": [59,60], 
    "span": [60, None]
    },
    {
    "slices": [89, 90],
    "indices": [84,85], 
    "span": [85, None]
    }
  ], 
  #   "MS695": [ #40  # The indices do not correspond to discontinuities. Beside the fingers, this subject is fine
  #   {
  #   "slices": [84, 85],
  #   "indices": [79,80], 
  #   "span": [80, None]
  #   },
  #   {
  #   "slices": [94, 95],
  #   "indices": [89,90], 
  #   "span": [90, None]
  #   }
  # ],
  "OR1135": [ #41 
    {
    "slices": [54, 60],
    "indices": [54,55], 
    "span": [55, None]
    }
  ],
  # "KH289": [ #34  The indices do not correspond to discontinuities, this subject is fine.
  #   {
  #   "slices": [79, 85],
  #   "indices": [74,75], 
  #   "span": [75, None]
  #   }
  # ]
  "HK1496": [ # Female 28
    {
    "slices": [0,0],
    "indices": [79,80], 
    "span": [80, None]
    },
    {
    "slices": [0,0],
    "indices": [84,85], 
    "span": [85, None]
    }
  ],
  "OR1135": [ #41 
    {
    "slices": [0, 0],
    "indices": [49,50], 
    "span": [50, None]
    }
  ],
  "GM1150": [ #41 
    {
    "slices": [0, 0],
    "indices": [54,55], 
    "span": [55, None]
    }
  ],
}


offset_infos = {**offset_infos_female, **offset_infos_male}
