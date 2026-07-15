# Hybrid PINN And Phased PINN Explainer

## Purpose

This note is meant as a discussion document for a colleague who understands graph neural networks reasonably well, but is less familiar with physics-informed neural networks. It describes:

1. the previous hybrid PINN approach we implemented,
2. the newer phased specialist approach,
3. what information is still missing for a more complete or "full" PINN formulation,
4. why the chosen structures made sense physically, even if the results have so far been mixed.

The project context is a surrogate model for an SFEM/FEM-style dataset. Each sample is a 3D object represented as a graph/mesh with node coordinates, local geometry features, boundary indicators, and target fields such as displacement `u`, stress tensor, and von Mises stress.

## PINN Background In Plain Terms

A standard supervised neural network learns a mapping from inputs to outputs by minimizing data error. A PINN tries to do more than that. It also asks the predicted field to satisfy the governing physical equations.

For linear elasticity, the usual logic is:

First, predict the displacement field `u(x)`. Then derive strain from spatial derivatives of `u`. Then derive stress from a constitutive law, for example isotropic Hooke's law with Young's modulus `E` and Poisson's ratio `nu`. Then require the stress field to satisfy force balance, usually written as equilibrium.

So the important PINN idea is that the network is not just trying to match labels. It is also trying to behave like a physically admissible field.

In this project, that idea is attractive because:

- we do have displacement and stress-like outputs,
- the problem is mechanical,
- and we would like a surrogate that is not only accurate but physically sensible.

The difficulty is that a full PINN needs the physical problem to be specified quite completely. Our dataset only gives part of that information.

## Data We Actually Have

At raw-data level, each sample contains the following core pieces:

- vertex coordinates,
- cell faces / facets,
- a fixed-facet indicator,
- a load class label such as small, medium, or large,
- nodal displacement `u`,
- nodal stress tensor,
- nodal von Mises stress.

In the cache / training pipeline, we additionally derive or store:

- graph edges and edge attributes,
- node normals,
- signed distance field / boundary distance,
- normalized coordinates `pos_m33`,
- per-sample normalized von Mises `von_mises_norm`,
- some richer geometric support for the PINN path such as cell centers, facet centers, facet normals, and node-to-cell adjacency.

That is already a useful surrogate-learning dataset. It is not, however, a complete PDE problem specification.

## The Previous Hybrid PINN Approach

### High-Level Idea

The previous approach was not a pure PINN and not a pure GNN. It was a hybrid.

The central idea was:

- use a strong graph surrogate as a coarse first-stage predictor,
- then use a PINN-like refinement model to improve the prediction while preserving physical structure.

In the most recent version, the frozen stage-1 GNN provided a coarse field, and the refinement model tried to improve displacement and especially normalized von Mises stress.

### Why This Made Sense

This design was motivated by a practical observation. A pure PINN-style model was being asked to solve a very difficult learning problem from scratch. The GNN baseline already showed that graph structure is highly informative for this dataset. So the hybrid model tried to keep the graph inductive bias while adding mechanics-inspired structure on top.

The expectation was:

- the GNN would capture geometric and graph-structural patterns quickly,
- the PINN branch would refine predictions in a physically meaningful way,
- and the combination might outperform either approach alone.

### Structure Of The Previous Hybrid PINN

The current hybrid PINN in [sfem_models_pinn.py](/C:/Users/tobr2/OneDrive/Documents/Masters/Semester%202/VT2/VT_Project/sfem_models_pinn.py) has four important ingredients.

The first ingredient is a frozen stage-1 GNN backbone. It receives graph inputs and produces coarse predictions such as displacement, stress, von Mises, and latent node features.

The second ingredient is a graph-conditioned refinement trunk. It combines:

- node features `x`,
- graph edges and edge attributes,
- load embedding,
- geometric auxiliary features,
- and selected stage-1 outputs or latent features.

The third ingredient is a displacement-centered mechanics branch. It predicts a displacement correction, builds strain from spatial derivatives of `u`, then computes constitutive stress, and then forms an equilibrium residual.

The fourth ingredient is a direct normalized-von-Mises residual head. This was added because the displacement-only refinement route was too indirect. Instead of hoping that better `u` would automatically produce much better von Mises, the network was allowed to predict a direct residual in `von_mises_norm`.

### Previous Hybrid PINN Diagram

```mermaid
flowchart LR
    A["Input sample<br/>geometry + graph + load + boundary info"] --> B["Frozen Stage-1 GNN"]
    A --> C["Hybrid PINN Graph Context"]
    B --> D["Coarse u, sigma, vm, latent"]
    D --> C
    C --> E["Refinement trunk"]
    E --> F["Delta u head"]
    E --> G["vm_norm residual head"]
    D --> H["Coarse vm_norm"]
    F --> I["Refined u"]
    I --> J["grad u -> strain"]
    J --> K["Constitutive sigma"]
    K --> L["Equilibrium residual"]
    H --> M["Final vm_norm = coarse + residual"]
    M --> N["Denormalized von Mises"]
```

### Data Flow In Words

The model starts with graph and geometric inputs. A frozen GNN predicts a coarse solution. The hybrid trunk then uses graph context and stage-1 information to predict a displacement refinement. From the refined displacement field, strain is computed using autograd on spatial coordinates. From strain, constitutive stress is computed under a bounded isotropic material assumption. This gives a physically meaningful stress pathway and allows equilibrium residuals to be computed.

At the same time, a direct `von_mises_norm` residual head predicts a correction to the coarse normalized von Mises field. That was meant to give the model a direct route to improve the target metric that mattered most, while still keeping physics-related quantities in the loop.

### What We Hoped To Achieve Physically

Physically, the hope was that displacement would remain the primary mechanical field. That is the most natural PINN-style formulation for elasticity. If the network predicts `u(x)` well, then strain and stress follow from mechanics rather than being arbitrary outputs. The equilibrium residual then acts as a physics regularizer, nudging the predicted field toward a mechanically admissible solution.

The added von-Mises residual head was a compromise. It acknowledged that the dataset and optimization problem were making it too hard for a purely displacement-mediated route to carry all the burden of stress reconstruction. So the model became "physics-informed, but pragmatically target-aware."

### Why This Approach Struggled

In practice, the model learned many of the easier objectives but not the most important one strongly enough. Boundary, equilibrium, and some auxiliary losses improved, but the per-sample von Mises quality remained far behind the GNN reference.

The main interpretation was that the network was being asked to do too many things at once. It needed to:

- preserve graph-structural information,
- refine displacement,
- satisfy physics-inspired losses,
- improve stress,
- improve raw von Mises,
- and improve normalized von Mises.

This created a crowded objective. The model found stable compromises rather than a strong solution for the actual downstream target.

## The New Phased Specialist Approach

### High-Level Idea

The phased approach breaks the problem into specialist stages instead of asking one large hybrid model to solve everything jointly.

The core intuition is simple. Displacement prediction, stress reconstruction, and consistency enforcement are related, but not identical tasks. By training separate models for each stage, each network gets a cleaner signal and a narrower responsibility.

This phased pipeline is implemented in [sfem_models_phased.py](/C:/Users/tobr2/OneDrive/Documents/Masters/Semester%202/VT2/VT_Project/sfem_models_phased.py) and is orchestrated through explicit phase selection and checkpoint dependencies in [sfem_orchestrator.py](/C:/Users/tobr2/OneDrive/Documents/Masters/Semester%202/VT2/VT_Project/sfem_orchestrator.py).

### Phase A: Displacement Specialist

Phase A predicts only displacement `u`, while still using physics-aware losses. It uses graph inputs, geometry, load embeddings, boundary indicators, and normalized coordinates for derivative calculations.

Its losses focus on:

- displacement supervision,
- boundary condition violation,
- equilibrium residual,
- and a light load regularization term.

The idea is that Phase A should become a cleaner mechanics-aware displacement model than the previous all-in-one hybrid.

### Phase B: Stress / von Mises Specialist

Phase B loads a frozen Phase A model and uses its predicted displacement, and optionally its latent features, as input. Phase B then focuses on predicting stress tensor and normalized von Mises.

This stage is meant to answer the question:

"Given geometry, load information, and a displacement estimate, can we reconstruct the stress-related outputs much better when that is the only main task?"

That is a narrower and arguably more realistic objective than forcing the same model to solve displacement, stress, von Mises, and mechanics all together.

### Phase C: Consistency / Refinement Specialist

Phase C loads both Phase A and Phase B as frozen upstream models. It then predicts a small refinement, primarily in normalized von Mises and optionally in stress.

This stage is intended to improve consistency between:

- the displacement field from Phase A,
- the constitutive stress implied by that displacement field,
- and the stress / von-Mises estimate from Phase B.

The key point is that Phase C is supposed to be small and corrective. It is not meant to become another giant monolithic solver.

### Phased Pipeline Diagram

```mermaid
flowchart TD
    A["Input sample<br/>geometry + graph + load + boundary info"]

    A --> B["Phase A<br/>u specialist"]
    B --> B1["Predicted u + latent"]

    A --> C["Phase B<br/>stress / vm specialist"]
    B1 --> C
    C --> C1["Predicted sigma + vm_norm + latent"]

    B1 --> D["Phase C<br/>consistency / refinement"]
    C1 --> D
    A --> D
    D --> E["Refined sigma / vm_norm / vm"]
```

### Why This New Approach Made Sense

This design came from the observation that the previous hybrid network was probably trying to optimize too many partially conflicting objectives at once. The phased approach keeps the general physics-informed spirit, but spreads the work across stages.

It also matches practical compute constraints. Each phase can be trained in a separate cluster job with its own wall-clock budget, and downstream phases can explicitly load the best or last checkpoint from earlier phases.

That makes the workflow easier to manage experimentally:

- Run 1 trains Phase A.
- Run 2 trains Phase B from a chosen Phase A checkpoint.
- Run 3 trains Phase C from chosen Phase A and B checkpoints.

## How The Data Flows In The New Pipeline

The first stage takes the original cached sample and predicts displacement. This is still the most PINN-like stage because it uses physics-aware losses and derives mechanics-related terms from the displacement field.

The second stage takes the same sample plus Phase A outputs. Instead of trying to re-solve mechanics from scratch, it uses the upstream displacement estimate as context. That makes the stress/von-Mises learning problem more focused.

The third stage takes both upstream outputs and learns a constrained residual. It exists to reduce mismatch between displacement-implied mechanics and stress/von-Mises predictions.

Conceptually, the staged design is much closer to a pipeline of specialists than to one universal network.

## What Is Missing For A Full PINN Formulation

This is the most important point for a discussion with someone experienced in PINNs.

The project is "physics-informed" in a meaningful sense, but it is not yet a full PINN formulation of the original mechanical problem. The reason is not mainly neural-network architecture. The reason is that the dataset does not specify the full boundary value problem.

### The Most Important Missing Information

The first missing piece is the **true applied load field**. We only have a coarse load class such as small, medium, or large. A full elasticity PINN would ideally need the actual load vector or traction field: where the force is applied, in what direction, with what magnitude, and over which nodes or surface facets. Without that, the equilibrium equation is only partially specified.

The second missing piece is the **Neumann boundary condition on the loaded boundary**. We know which region is fixed, at least approximately, but we do not know the traction boundary values on the non-fixed loaded surface. In a proper mechanics PINN, Dirichlet and Neumann conditions are both central. Missing the traction side means the physics loss cannot faithfully represent the real PDE problem.

The third missing piece is the **exact loading location and distribution**. A scalar load class is far weaker than a full boundary-condition description. Two samples with the same "large" label may still represent very different physical forcing patterns if the location or contact area differs.

The fourth missing piece is the **full constitutive specification per sample**, if it is not constant. At the moment, the hybrid PINN assumes a bounded isotropic elastic law with learned or fixed effective material parameters. If the real data comes from varying material properties, anisotropy, or nonlinear constitutive behavior, then the PINN is solving the wrong physics even if the equations are implemented perfectly.

The fifth missing piece is the **body-force specification**, if any exists physically. We currently allow a learned bounded body-force correction, but that is not the same as knowing the real volumetric forcing. In a true PINN, the forcing term should be part of the problem statement, not a learned correction invented to absorb missing information.

The sixth missing piece is the **precise physical units and scaling conventions needed for strict PDE consistency**. The surrogate can still work without perfect unit bookkeeping, but a true PINN benefits greatly from knowing exactly how coordinates, displacements, stresses, and forces relate dimensionally.

### Why These Missing Pieces Matter

A PINN is strongest when the PDE and boundary conditions are well specified. Then the network is not only matching data; it is approximating the solution to a known physical problem. If key terms are missing, the model can still use physics-inspired regularization, but it is no longer solving the original PDE cleanly.

That is exactly our situation. We can say:

"We have enough information to build a hybrid physics-informed surrogate."

But we cannot honestly say:

"We have a fully specified elasticity PINN for the original problem."

### Summary Table Of Missing Information

| Missing datum | Why it matters for a full PINN |
|---|---|
| Exact nodal or facet force vectors | Needed to specify the forcing term or traction BCs |
| Exact loaded boundary / contact region | Needed to know where Neumann conditions act |
| Load direction and distribution | Needed to make equilibrium physically meaningful |
| True Neumann traction values | Core part of the elasticity boundary value problem |
| Sample-specific material law or property field | Needed if the dataset is not homogeneous isotropic elasticity |
| True body-force field, if present | Needed for a proper PDE right-hand side |
| Strict unit-consistent physical scaling | Important for stable and meaningful PDE residuals |

## What We Already Have That Does Support PINN-Like Modeling

It is also worth being fair about what is already available. We do have several useful ingredients:

- geometry,
- graph connectivity,
- boundary fixation indicators,
- displacements,
- stress tensors,
- von Mises targets,
- and enough geometric structure to compute spatial derivatives and mechanics-inspired residuals.

That is why the current methods are not "fake PINNs." They are better described as **physics-informed hybrid surrogates under incomplete problem specification**.

## A Good Short Way To Explain The Two Approaches

If I had to summarize both approaches verbally to a colleague, I would say the following.

The previous approach was a single hybrid model. It used a frozen graph neural network as a coarse predictor, then refined the result with a PINN-like model that tried to predict displacement, derive mechanics, and directly correct normalized von Mises stress. The idea was to combine graph inductive bias with elasticity-inspired structure. It made sense, but the optimization objective was too crowded.

The new approach separates responsibilities. First, a displacement specialist learns `u` in a more PINN-like manner. Then a stress/von-Mises specialist learns the stress-related targets using displacement as upstream context. Finally, a small refinement stage enforces consistency and makes targeted corrections. This is less elegant than a single fully unified model, but more practical and experimentally controllable.

## What To Ask A PINN Expert Specifically

When discussing this with a colleague who knows PINNs well, the most useful questions are probably these.

First, given only load classes and not true traction boundary conditions, what is the most principled physics loss to use? Should equilibrium remain central, or should it be treated as a softer regularizer?

Second, if displacement is available as supervision but the loading side is incompletely specified, is a displacement-first PINN still the best primary field, or should the problem be recast more as a constrained operator-learning task?

Third, under incomplete PDE specification, is a staged specialist pipeline a more defensible scientific design than a single large hybrid PINN?

Fourth, what minimum extra metadata would most improve the formulation? In my view, the answer is probably true force vectors and traction boundary information.

## Final Takeaway

The previous hybrid PINN tried to solve too many interconnected tasks in one model. The new phased approach tries to split that into mechanically meaningful stages. Both approaches are physically motivated, but both are limited by the fact that the dataset does not fully specify the original mechanical boundary value problem.

So the honest framing is:

- we are building increasingly structured physics-informed graph surrogates,
- not yet a complete first-principles elasticity PINN,
- and the key barrier to a fuller PINN formulation is missing boundary-condition and loading information, not just network design.
