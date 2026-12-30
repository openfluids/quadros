# Vortex fields

Quadros differentiates the three velocity components on each 3D spectral element at its Gauss–Lobatto–Legendre nodes. The coordinates supply the local Jacobian, so the derivatives refer to physical coordinates even on a curved element. The velocity gradient has entries `G[i,j] = ∂uᵢ/∂xⱼ`.

- `omx`, `omy` and `omz` are the components of curl **u**.
- Let `S = (G + Gᵀ)/2` and `Ω = (G − Gᵀ)/2`. Quadros uses `Q = (‖Ω‖² − ‖S‖²)/2` with Frobenius norms.
- `lambda2` is the middle eigenvalue of `S² + Ω²`. The squares are matrix products.

A missing velocity component rules out these derived fields. Pressure-only rendering avoids gradient computation.

## Shared nodes

The default keeps each element's own gradient. For continuous velocity with discontinuous derivatives, neighboring elements can disagree on a face. Set `gradient_averaging` in the root JSON to `"count"` or `"mass"` to average the gradient tensor before calculating vortex scalars. Count gives each contribution equal weight. Mass uses the product of the three GLL quadrature weights and the absolute Jacobian determinant. Stored snapshot arrays stay unchanged.

```json
{
  "field": "q",
  "iso": 0.1,
  "gradient_averaging": "mass",
  "gradient_tolerance": 0.00001,
  "gradient_margin": 1.0,
  "views": ["iso"],
  "resolution": [1280, 720]
}
```

Averaging requires compatible 3D element shapes. Nodes match by physical distance. Keep the positive tolerance below the smallest spacing between distinct nodes. Coincident but disconnected boundaries cannot be distinguished by position. Keep averaging off in that case.

For bounded vortex scenes the nonnegative margin expands the enclosing box in mesh units. Include neighboring elements that can contribute shared nodes. An unrestricted vortex scene includes the full mesh. Check `render_quality.gradient_average_stats` in the snapshot manifest for participating elements, total nodes and shared groups.

The [analytical tests](../tests/test_vortex_fields.py) cover rigid rotation on a curved element, pure strain, polynomial derivatives, shared-face jumps and integrated element mass.
