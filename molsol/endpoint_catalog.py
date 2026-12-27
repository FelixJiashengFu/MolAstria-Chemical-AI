"""Public endpoint names. Importable by the desktop without loading torch."""
ENDPOINTS=('auto','water','buffer','intrinsic','kinetic')
LABELS={'auto':'综合水相','water':'常规水相','buffer':'近中性缓冲液','intrinsic':'本征溶解度','kinetic':'动力学溶解度'}
ENDPOINTS14=('auto','water','literature','buffer','intrinsic','kinetic')
LABELS.update(literature='文献水相',screen74='pH 7.4 筛选',temperature='纯水温度趋势')
SHORT={'auto':'综合水相','water':'常规水相','buffer':'缓冲液','intrinsic':'本征 S₀','kinetic':'动力学','literature':'文献水相'}
TIPS={'literature':'ChEMBL 文献中未标明缓冲条件的水相记录，不能据此确认是纯水。','auto':'没有具体条件时，综合常规水相及近中性药物化学实验。','water':'常规水相实验，未保证全部为严格的纯水条件。',
      'buffer':'近中性缓冲液或明确 pH 条件，不代表某个精确的 pH。',
      'intrinsic':'未电离形态的本征溶解度 S₀，可输入已知 pKa 推演理想单元酸碱。',
      'kinetic':'单独估计动力学实验结果，可能依赖测量时间。'}
