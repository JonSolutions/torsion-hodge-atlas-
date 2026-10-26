Repair `/app/solver.py`. Keep this command line:

`python /app/solver.py INPUT.json OUTPUT.json`

The verifier grades the final `/app/solver.py` in a fresh, separate image. At grading time, only Python's standard library, NumPy 2.3.3, and SymPy 1.14.0 are available. Packages you install during your agent run are not carried into that image. Keep the submitted solver within those available dependencies. The verifier runs each of five sealed cases as a separate invocation and allows at most 60 seconds per case.

The input is a finite free chain complex

$$C_2 \xrightarrow{\text{boundary\_2}} C_1 \xrightarrow{\text{boundary\_1}} C_0$$

written in fixed integer bases. `boundary_1` is an $ n_0 \times n_1 $ integer matrix, `boundary_2` is an $ n_1 \times n_2 $ integer matrix, and every input satisfies $ \text{boundary\_1} \times \text{boundary\_2} = 0 $ exactly.

Your solver has two jobs. First, recover the exact integral first homology

$$H_1 = \ker(\text{boundary\_1} : \mathbb{Z}^{n_1} \to \mathbb{Z}^{n_0}) / \text{im}(\text{boundary\_2} : \mathbb{Z}^{n_2} \to \mathbb{Z}^{n_1})$$

Return its free rank and its nontrivial torsion invariant factors. If

$$H_1 \cong \mathbb{Z}^\beta \oplus \mathbb{Z}/d_1 \oplus \dots \oplus \mathbb{Z}/d_t$$

then `torsion` is `[d1, ..., dt]`, with every $ d_i > 1 $, positive, and in invariant-factor order so each entry divides the next.

`cycle_classes` contains named integer vectors $ z $ that are guaranteed to satisfy $ \text{boundary\_1} \times z = 0 $. For each one, return the order of its class in integral $ H_1 $. The order is the least positive integer $ k $ for which $ k z $ is an integer linear combination of the columns of `boundary_2`. Return the integer when it exists, including $ 1 $ for a boundary class. Return the string `"infinite"` when no positive integer works.

Second, compute weighted real Hodge data for each item in `metrics`. A metric supplies positive `edge_weights`. Let $ W $ be the diagonal matrix of those weights. The inner product on $ C_1 $ is

$$\langle x, y \rangle_W = x^T W y$$

The bases of $ C_0 $ and $ C_2 $ use the ordinary Euclidean inner product. With these conventions the adjoints are

$$\text{boundary\_1}^* = W^{-1} \text{boundary\_1}^T$$

and

$$\text{boundary\_2}^* = \text{boundary\_2}^T W$$

The weighted harmonic subspace is

$$H_W = \ker(\text{boundary\_1}) \cap \ker(\text{boundary\_2}^*)$$

For every signal $ x $, return its unique $ W $-orthogonal decomposition

$$x = \text{boundary} + \text{harmonic} + \text{coboundary}$$

with $ \text{boundary} \in \text{im}(\text{boundary\_2}) $, $ \text{harmonic} \in H_W $, and $ \text{coboundary} \in \text{im}(\text{boundary\_1}^*) $.

Each input also supplies `periods`, a $ \beta \times n_1 $ matrix where $ \beta $ is the free rank of integral $ H_1 $. Its rows are fixed homology-period functionals. They annihilate integral boundaries and their restrictions to the free homology are independent. For every metric, return a harmonic basis with exactly $ \beta $ vectors. If those vectors are $ q_1, \dots, q_\beta $ and the period rows are $ p_1, \dots, p_\beta $, normalize the basis by the ordinary row/vector pairing $ p_i q_j = 1 $ when $ i = j $, and $ 0 $ otherwise.

Each metric supplies positive integer `face_costs` for the oriented 2-cell basis.

Add a `fillings` entry for every named `cycle_classes` item, in the same order. If the class has finite order $ k $, find an integer 2-chain $ y $ satisfying $ \text{boundary\_2} y = k z $. Among all such 2-chains, minimize $ \sum_j \text{face\_costs}[j] y_j^2 $. Return the integer `coefficients` and their exact integer `energy`. When several fillings share the minimum, return the lexicographically smallest coefficient list, comparing the earliest different position first. If the class has infinite order, set both fields to `null`. There are no coefficient bounds. Valid inputs for this task have $ \operatorname{rank}_{\mathbb{Z}} \ker(\text{boundary\_2}) \le 2 $, including cases with no 2-cells or no nonzero 2-boundaries.

`paired_observations` contains requests with a unique `name`, integer `left_cycle` and `right_cycle` vectors, and a positive integer `bond_strength`. Both cycles are guaranteed to be boundaries of integer 2-chains. Find integer coefficient vectors `left_coefficients` and `right_coefficients` whose images under `boundary_2` are exactly their respective cycles. Use the same pair for every metric.

For each metric, let its face costs be `c`, its cost sum be `S`, and the pair's bond strength be `a`. The pair energy under that metric is `E = sum(c[j] * (left[j]**2 + right[j]**2 + a * (left[j] - right[j])**2))`. Compare `E/S` as exact rational numbers. Among all valid integer pairs, minimize the largest scaled energy across the supplied metrics. Break ties by minimizing the sum of scaled energies, then by the lexicographically smallest concatenation of the left and right coefficient lists. Report each request once in top-level `robust_fillings`, in the input order. Report the worst and total scaled energies as reduced `[numerator, denominator]` integer pairs with positive denominators. An empty request list produces an empty output list. Every valid input has at least one metric.

`filling_groups` is an optional input list. Each group has a unique `name`, exactly three boundary cycles in `cycles`, and three `couplings`, one for every pair of cycle indices. A coupling has integer indices `u` and `v` with `0 <= u < v < 3`, a positive integer `strength`, and a positive integer `area_strength`. Every listed cycle is guaranteed to be the boundary of an integer 2-chain. Choose one integer 2-chain for each cycle and use the same three chains for every metric.

For one metric with face costs `c`, write the chains as `y[0]`, `y[1]`, and `y[2]`. Start the integer group energy with `sum_i sum_j c[j] * y[i][j]**2`. For a coupling `(u, v, a, b)`, add the disagreement term `a * sum_j c[j] * (y[u][j] - y[v][j])**2` and the oriented-area term

`b * sum_{j<k} c[j] * c[k] * (y[u][j] * y[v][k] - y[u][k] * y[v][j])**2`.

Each group also has integer `area_modulus` (at least 2) and `area_residue` (from 0 through `area_modulus - 1`). Define `T = sum_{(u,v,a,b)} b * sum_{j<k} (y[u][j] * y[v][k] - y[u][k] * y[v][j])`, using the group's couplings. Only triples satisfying `T % area_modulus == area_residue` are valid. The input guarantees at least one valid triple.

Let `Q` be the node-plus-disagreement part and `A` the oriented-area part for that metric, and let `S = sum(c)`. Compare the exact scaled value `Q/S + A/S**3`, equivalently `(Q*S**2 + A)/S**3`. Across all metrics, minimize the largest scaled group energy. Break ties by minimizing the sum of scaled group energies, then by the lexicographically smallest flattened coefficient list `y[0] + y[1] + y[2]`. Report the result in top-level `group_fillings`, in input order, with `coefficients` equal to the three coefficient lists. Report `worst_scaled_energy` and `total_scaled_energy` as reduced `[numerator, denominator]` pairs with positive denominators. An empty `filling_groups` list produces an empty output list. When `boundary_2` has no columns, `paired_observations` and `filling_groups` are empty.

Write one JSON object with exactly these top-level fields:

```json
{
  "homology": {
    "free_rank": 0,
    "torsion": []
  },
  "class_orders": {
    "class_name": "infinite"
  },
  "metrics": [
    {
      "name": "metric_name",
      "harmonic_basis": [[0.0]],
      "decompositions": [
        {
          "name": "signal_name",
          "boundary": [0.0],
          "harmonic": [0.0],
          "coboundary": [0.0]
        }
      ],
      "fillings": [
        {
          "name": "class_name",
          "coefficients": [0],
          "energy": 0
        }
      ]
    }
  ],
  "robust_fillings": [
    {
      "name": "pair_name",
      "left_coefficients": [0],
      "right_coefficients": [0],
      "worst_scaled_energy": [0, 1],
      "total_scaled_energy": [0, 1]
    }
  ],
  "group_fillings": [
    {
      "name": "group_name",
      "coefficients": [[0], [0], [0]],
      "worst_scaled_energy": [0, 1],
      "total_scaled_energy": [0, 1]
    }
  ]
}
```

You have 10800 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.