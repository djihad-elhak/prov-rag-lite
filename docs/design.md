# Design

Pipeline: context building -> generation with citations -> claim/quantity extraction -> support check and influence scoring (independent) -> PROV-O graph -> verifier -> metrics.

Quantity tuple: (value, unit, scale, metric, entity, period).
Cost: scoring a fixed response with leave-one-out takes n+1 forward passes.
Support and influence are computed independently and stored on the same `prov:Usage`.

Fill in interface details here as modules are implemented.
