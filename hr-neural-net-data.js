export const C = {
  REJECT: { c: [0.100, 0.033], ic: 'A' },
  INTERN_OFFER: { c: [0.475, 0.250], ic: 'B' },
  DIRECT_HIRE: { c: [0.875, 0.700], ic: 'V' }
};

export const SAL_MAX = 150;

export const FIELDS = [
  ['x1', 0, 100],
  ['x2', 0, 60],
  ['x3', 0, 150],
  ['x4', 0, 100]
];

export const TRAINING_RULES = {
  competenceWeights: [0.45, 0.30, 0.25],
  salaryBase: 25,
  salarySpan: 115,
  salaryNoise: 6,
  probabilitySlope: 7,
  probabilityCenter: 0.45
};