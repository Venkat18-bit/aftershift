# Member 3 notes: active ADP (agents/adp.py)

## TransitionModel (learned model)
**Equation (AIMA Ch. 22, maximum-likelihood model):**
P̂(s′|s,a) = N(s,a,s′) / N(s,a), and expected immediate cost
ĉ(s,a) = Σ_s′ P̂(s′|s,a)·c(s,a,s′) = (total cost observed for (s,a)) / N(s,a).

The ADP agent maintains a maximum-likelihood model of the environment learned from experience
(Russell & Norvig 2021, Ch. 22). For each state–action pair it counts N(s,a) and, for each observed
successor, N(s,a,s′), giving P̂(s′|s,a) = N(s,a,s′)/N(s,a). Because our task minimises travel cost
rather than maximising reward, the model records the total cost observed for each (s,a); the mean
cost equals the expected immediate cost Σ_s′ P̂(s′|s,a)c(s,a,s′), so outcome-dependent costs such as
blocked-move penalties are represented exactly in expectation.

## Value iteration (cost version)
**Equation (AIMA Ch. 17 Bellman update, adapted to costs):**
U(G) = 0;  U_{i+1}(s) = min_a Σ_s′ P̂(s′|s,a)·[c(s,a,s′) + γ·U_i(s′)] = min_a [ĉ(s,a) + γ·Σ_s′ P̂(s′|s,a)·U_i(s′)],
stopping when δ = max_s |U_{i+1}(s) − U_i(s)| < ε, or after a maximum number of sweeps.

After updating its model, the ADP agent solves the learned MDP by value iteration (Russell & Norvig
2021, Ch. 17). Because the task minimises cost, the book's maximisation over expected reward becomes a
minimisation over expected cost, and the goal is an absorbing state with U(G) = 0. We use γ = 1, so
U(s) is the expected travel cost from s to the goal, in the same units as the A* oracle. Since AIMA's
stopping test ε(1−γ)/γ is undefined at γ = 1, we stop when the largest change in one sweep is below
ε = 10⁻⁶, with a cap on the number of sweeps; the number of sweeps is logged as a measure of planning
cost. Actions never tried have no model and are left out, and states never left keep their optimistic
initial value 0; the exploration function (next step) plugs into a hook in the update.

## Design decisions
- **γ = 1 (no discounting).** Each episode ends at the goal G, all move costs are positive and G is
  reachable (the map validator guarantees this even with every door closed). This is an episodic
  stochastic-shortest-path problem, for which undiscounted value iteration converges (Bertsekas &
  Tsitsiklis). AIMA uses γ < 1 to guarantee convergence on infinite-horizon problems, which we do not
  have. With γ = 1, U(s) is the expected total travel cost from s to G, in the same units as the A*
  oracle's path cost, so ADP values and excess cost can be compared to the oracle directly.
- **Unseen states start at U = 0.** Every move costs more than 0, so the true cost-to-go of any
  non-goal state is greater than 0. U = 0 is therefore an optimistic lower bound: an unknown state
  looks cheap, which draws the agent towards it. This plays the same role as AIMA's optimistic
  reward R⁺ for unexplored states.
- **Synchronous ("Jacobi") sweeps, as in AIMA.** Each sweep computes U_{i+1} only from U_i, so results
  do not depend on the order in which states are visited. This keeps runs reproducible across machines.
- **Actions kept in first-tried order (dict as an ordered set, not a set).** Jacobi sweeps make the
  values independent of iteration order, but the agent's action choice (argmin over Q) breaks ties by
  iteration order. Python randomises string hashing per process, so a set could pick different
  actions in two runs with the same seed. Insertion order keeps runs exactly reproducible.
  The model's states and the states swept by value iteration use the same pattern (model states in
  first-seen order, then unseen goals), so the values U also come out in the same order in every run.
- **Sweep cap.** A state whose only known actions loop back to itself (e.g. trying a closed door) has
  no known route to G, and its U grows by the move cost each sweep. The cap stops this; the
  exploration function and further experience then supply a route.
