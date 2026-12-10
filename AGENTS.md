# ModularRL development context

## Purpose and scope
- An RL library for research and education. Aims for a structure that can extend from Sutton & Barto tabular RL to DQN, A2C, PPO, SAC, Dyna, and World Model families. Do not treat all target algorithms as implemented.
- Keep simple Base Classes that beginners can understand, and explicit I/O contracts that researchers can swap freely.
- GUI is out of scope for now. Component independence and swappability are core requirements.
- Do not introduce new abstraction layers, unnecessary Registries, or GUI code.

## Current repository scope
- Currently a reference implementation of Model, experience data (Transition/TransitionBatch/Episode), ReplayBuffer, TD(0)/MC Return, tabular TD updates, Neural TD Loss, TabularQLearner, TabularSARSALearner, DQNLearner, DP, on/off-policy MC Prediction/Control, and TD(0) Prediction. Runnable: FrozenLake Q-learning, CartPole DQN, Sutton Gridworld DP/MC/TD comparison, and textbook Gridworld MC/TD Control. Runner, Agent, off-policy SARSA, other Neural Learners, and WorldModel/Planner are not included yet.
- The Model contract and file layout below are already implemented. Review the existing implementation first and do not create duplicate layers.
- Integer inputs are normalized to torch.long by default. Continuous observations stored as integers use an explicit InputAdapter dtype setting.
- Distributional results may be carried in the output payload, but the corresponding estimators/selectors and learning algorithms are not implemented.
- Model.act uses no_grad; the caller sets train/eval mode. action is a Tensor; a future Runner converts it to Python/NumPy at the environment boundary.
- Preserve existing public imports and Base Class compatibility aliases. Model.evaluate_q is an optional extension path for action-conditioned critics.

## Composition
- Runner = Environment + Agent
- Agent = Model + Learner
- Model = InputAdapter + Representation + Estimator + ActionSelector
- Learner = Buffer + TargetGenerator + UpdateRule + optional WorldModel/Planner
- This is the logical composition of the target learning system. TabularQ/DQN/TD0 Learners take an external TransitionBatch and MC Learners an external Episode; they do not own or sample a Buffer or environment.

## Target Model contract
- InputAdapter: converts NumPy, PyTorch Tensor, and scalar inputs to Tensor. Keeps the integer dtype of tabular state indices.
- Representation: Tensor -> Tensor. No NumPy conversion. Supports Identity and MLP first.
- MLPRepresentation: `input_dim`, `hidden_dims=(128,)`, `activation=nn.ReLU`. `output_dim` is the last hidden dimension.
- Estimator: Tensor features -> EstimatorOutput.
- EstimatorOutput: separates `policy` and `values`.
- ValueOutput: `v`, `q` (tuple), `advantage`. Designed to hold scalar and distributional results.
- ActorCriticEstimator: wrapper combining a PolicyEstimator and a ValueEstimator.
- ActionSelector: EstimatorOutput -> ActionOutput(`action`, `log_prob`). Uses meaningful output fields, not Estimator implementation classes.
- Model.forward(observation) -> EstimatorOutput.
- Model.act(observation) -> ActionOutput.
- Model supports both NumPy and Tensor inputs.

## Target file layout
Paths are relative to the Python package root.
- `data/outputs.py`, `data/experience.py`, `data/updates.py`, `data/mdp.py`, `data/episode.py`
- `model/rl_model.py`, `model/input_adapter.py`
- `component/representation/{base,identity,mlp}.py`
- `component/estimator/{base,actor_critic}.py`
- `component/estimator/policy/`, `component/estimator/value/`
- `component/action_selector/`
- `component/buffer/`, `component/target_generator/{base,td0,monte_carlo}.py`
- `component/update_rule/{tabular,td_loss}.py`
- `learner/{__init__,tabular_q,tabular_sarsa,dqn,mc_prediction,mc_control,off_policy_mc_prediction,off_policy_mc_control,tabular_td0}.py`
- `dp/{__init__,algorithms}.py`, `environment/{__init__,gridworld,dlfs4_gridworld,episode_sampler,tabular_env,episode_collection}.py`

## TargetGenerator contract
- TD0TargetGenerator computes only the target formula from externally computed reward, next_value, and terminated Tensors. It does not reference Model, Buffer, or Optimizer.
- The three inputs must share shape and device. reward/next_value share a floating dtype, terminated is bool; no automatic broadcasting or input conversion.
- Choosing next_value and applying no_grad/detach is the caller's (Learner's) responsibility. terminated stops bootstrapping, but ordinary time-limit truncation may bootstrap. Distinguish episode boundaries from bootstrap masks.

## UpdateRule contract
- No common BaseUpdateRule. TabularV/QUpdateRule update Tensor tables directly; TDLossUpdateRule computes the signed TD error and scalar loss from external prediction/target.
- TD error is `target - current_value`. Tabular updates modify the original table in place under no_grad, in input order, with targets copied and fixed before updating. Do not replace duplicate indices with a single batched advanced-indexing operation.
- Neural keeps the graph of prediction/target. loss_fn returns unreduced loss with the same shape as its inputs; weights multiply per-sample loss without normalization, then the mean is taken.
- Calling the Model, choosing the bootstrap, Optimizer zero_grad/backward/step, and Target Model updates are the Learner's responsibility. Detaching TD error for logging/priority is also done by the Learner.

## TabularQLearner contract
- `TabularQLearner(model, target_generator, update_rule).learn(batch)` combines a TabularQEstimator Model, TD0TargetGenerator, and TabularQUpdateRule. ActionSelector is optional and not used for learning.
- Each input field is `(B,)`. Normalize integer state/action indices to long and match the batch to the current q_table's device and floating dtype. Representation must preserve table state indices.
- Under no_grad, first compute the per-action max of next-state Q and the batch target, then update with the existing UpdateRule. The returned signed TD error keeps row order and has no graph. Do not duplicate the formula in the Learner.
- Buffer storage/sampling, environment termination/reset, and providing the real final observation are the caller's responsibility. Tabular has no Optimizer; the FrozenLake example uses the required Gymnasium dependency.

## TabularSARSALearner contract
- TabularSARSALearner(model, target_generator, update_rule).learn(batch, next_action=...) reuses the same TabularQEstimator/TD0TargetGenerator/TabularQUpdateRule and gathers Q of the actual next action. It does not select actions or substitute max Q.
- next_action is a (B,) integer Tensor; B=1 also accepts an integer scalar. If all rows are terminal, pass None; for terminal rows in a mixed batch, pass a valid action ID that is ignored (e.g., 0). Truncated-only rows bootstrap with the next action at the real last observation.
- For B>1, targets are fixed before updating and duplicate pairs are updated sequentially by the existing Rule. Online SARSA calls B=1 in time order; the next action is selected once externally before learning and executed unchanged at the next step. An action selected at truncation is used only for bootstrapping. Do not add Transition fields.

## DQNLearner contract
- `DQNLearner(online_model, target_model, optimizer, target_generator, update_rule).learn(batch)` gathers the selected-action prediction `(B,)` from a single scalar discrete Q `(B, A)`, builds the TD0 target from no_grad target max Q, then runs the existing TDLossUpdateRule and Optimizer. The returned TDLossOutput's signed td_error and scalar loss are detached pre-update values.
- Online/Target share structure, device, and floating dtype, and do not share Parameter or Buffer storage. The Optimizer contains only Online Parameters. Target is run frozen in eval; the caller sets Online train/eval.
- The initial copy and later hard copies are called explicitly via `sync_target()`. It also copies Parameters and nonpersistent Buffers; incompatible structures fail. Sync period, exploration decay, and warm-up belong to examples/the future Runner.
- Keep the TargetGenerator/UpdateRule gradient contracts and existing Model API. Optimizer checkpoints are the responsibility of future Learner checkpoints. Double DQN, n-step, gradient clipping/AMP are not implemented yet.

## Tabular DP contract
- TabularMDP stores TransitionOutcome(probability, next_state, reward, terminated) in `transitions[state][action]` for a known environment. Its role differs from the inference Model, experience Transitions, and learned WorldModels; probability sums are checked at construction.
- DP computes expectations over all outcomes without sampling experience. Uses CPU NumPy float64 V `(S,)` and Policy `(S, A)`. Moving values into the existing Tensor-based Model/Learner is the caller's explicit conversion responsibility.
- Policy Evaluation and Value Iteration use synchronous sweeps. Policy Improvement assigns equal probability to actions with exactly equal max Q; Policy Iteration judges stability by whether the policy matrix is identical.
- Iteration limits are reported as DPResult.converged=False. If evaluation fails, Policy Iteration does not proceed to improvement and returns the last evaluated Policy and Value. At gamma=1 it does not automatically detect proper policies or guarantee convergence.
- The known kernel and per-state policy probabilities in `environment/gridworld.py` are reused for MC/TD Prediction. DP keeps NumPy expectation computation and is not forcibly merged into the Episode Sampler or Tensor Learners. No Dyna Planner yet.

## MC Prediction contract
- Episode preserves the order, continuity, and boundaries of existing Transitions and copies NumPy/Tensor inputs into owned CPU Tensors with dtype kept and no graph. Transitions after a finished episode or discontinuous transitions are rejected. No general (T,B) Trajectory is created.
- MonteCarloReturnGenerator computes full returns backward from floating rewards `(T,)`. It preserves gradients without bootstrapping and is not forced to inherit the TD BaseTargetGenerator.
- MCPredictionLearner(model, return_generator, visit_mode="first") selects forward first/every visits on the TabularVEstimator table, increments count, then updates the sample average by `(G-V)/count`. learn returns full time-ordered Returns `(T,)` with no graph.
- Only terminated=True episodes may be learned by MC. Truncated-only and open episodes are rejected; if both flags are True, treat it as confirmed termination. The final next_observation is not an extra visit.
- visit_counts is a Learner long Tensor not included in Model.state_dict. On resume, restore the V-table and counts together with the same gamma, visit_mode, and policy. Environment RNG and action-selection RNG are separate learning state.
- Keep TabularEpisodeSampler's existing public API and RNG/termination contract for compatibility. New examples and notebooks collect with collect_episode from Gymnasium environments. The default MC example stops the experiment explicitly instead of discarding truncated-only episodes and continuing.

## On-policy MC Control contract
- TabularMCControlLearner(model, return_generator, visit_mode="first") updates the existing TabularQEstimator Q-table directly. The first/every visit unit is time-ordered (state, action) pairs; counts are long (S,A). Returns use the existing Generator; only the sample-average formula lives in the Learner.
- learn(episode) learns only naturally terminated episodes under no_grad and returns Returns (T,) for every time step in table dtype/device. It does not modify the input episode or count the last next_observation as an extra visit. Save and restore Model and counts together.
- Action selection belongs to the existing Model/ActionSelector, collection to collect_episode. Q and epsilon are fixed during collection; the policy changes for the next episode after updating. The Learner does not own the environment, MDP, Sampler, or Optimizer. Epsilon schedules and deterministic greedy evaluation are external.

## Runtime environment contract
- Gymnasium is a required dependency; the examples extra only keeps install compatibility. TabularMDP is the mathematical model for DP; TabularEnv is a gymnasium.Env sampling that kernel. Do not change Model/Learner APIs.
- Use reset/step/render/close and Discrete spaces. Environments start with super().reset(seed=seed) and use np_random only to choose start and outcomes. Policy/Model/Learner and action RNG are the caller's responsibility; never use the global NumPy RNG.
- Sutton starts uniformly over non-terminal states; DLFS4 starts at fixed state 7. The start_state reset option applies to one episode only and terminal starts are rejected. Require reset before step and after natural termination.
- Use the official TimeLimit for maximum length. The caller resets on terminated or truncated and preserves the real final observation. A natural termination at the limit may set both flags True; do not merge them.
- collect_episode(env, select_action, seed=None, options=None) accepts an int or ActionOutput callback. The ActionOutput's log_prob is copied before step, at selection time, into an owned CPU Tensor with no graph; the int path keeps None. It handles only discrete state/action collection and owns no policy, learning, or extra RNG. DP keeps the original TabularMDP expectation computation.

## Off-policy MC Prediction contract
- OffPolicyMCPredictionLearner uses a TabularVEstimator, the existing Return Generator, and a fixed Target Policy (S,A). Every transition must carry log b from selection time; do not recompute past probabilities from the current Behavior Model/Q/epsilon.
- rho is the product of pi/b from the current action to the episode's last action. First/Every are time-ordered state visits; Ordinary is sum(rho*G)/N, Weighted is sum(rho*G)/sum(rho). Weight=0 still counts; if cumulative weight is 0, Weighted V is kept.
- Count (long), weight sum, and weighted return sum (float64) are separate (S,) learning state. Restore them together with the Model, fixed Target/gamma/method/visit_mode, and RNG. V dtype/device follow the Model; non-finite statistics or unrepresentable weights/values fail before the episode update.
- Coverage (pi>0 ⇒ b>0) is the caller's responsibility. The selected action's log_prob alone cannot verify support of unobserved actions. The learner owns no environment or Behavior Model and does not implement Control/SARSA or per-decision IS.

## Off-policy MC Control contract
- OffPolicyMCControlLearner(model, return_generator) updates the existing TabularQEstimator table and float64 weight_sums C(S,A). learn returns full time-ordered Returns (T,) without graph in table dtype/device.
- Process the completed episode backward. Starting with W=1, do C+=W, Q+=(W/C)*(G-Q), then check the argmax of the updated Q (ties to the lowest action ID). If the recorded action differs, stop; if equal, compute W for the previous step using the recorded log b. Do not multiply the current action's ratio before the Q update.
- Collection and exploration belong to the external Model/Selector and Gymnasium. Integer callbacks still work, but this Control requires sampling-time log_prob for every action. Do not add Ordinary/First/Every options, a Target Model, policy matrices, or a common BaseLearner.
- Working copies of Q and C prevent partial updates on non-finite numeric failures and keep the existing table storage. Restore Model with C, gamma, and collection RNG together; coverage is the caller's responsibility.

## TD(0) Prediction contract
- `TabularTD0PredictionLearner(model, target_generator, update_rule).learn(batch)` combines a TabularVEstimator Model with the existing TD0TargetGenerator/TabularVUpdateRule. It matches state/reward/termination fields `(B,)` to the table's device and dtype, and does not use action, policy, MDP, or Buffer for learning.
- Under no_grad, compute all next V and targets first, then update the original V-table. For B>1, targets are fixed before updating and duplicate states follow the existing Rule's sequential update. Per-transition online TD uses B=1 learn calls in time order. Returned signed TD error is `(B,)` with no graph.
- Only terminated stops bootstrapping. Providing the real final observation is the collector's responsibility. The comparison example passes the same completed episodes to MC and TD, and TD processes already-collected episodes sequentially. There is no streaming Runner yet; cutoffs during comparison are reported before any Learner update.

## Readability and input validation
- Readability First: write public methods so the core flow of formulas and algorithms reads easily.
- Split input validation into short methods such as `_validate()` in the Components that need it. Separate data extraction from validation without needlessly multiplying methods.
- Trust internal types and I/O contracts. Check clearly only important contract violations, such as missing required inputs or semantically wrong wiring.
- Do not validate the same input twice in one public call. Validate configuration values when they are set.
- Do not add abstract classes or a validation framework for validation, and do not force a common validation method on every Base Class.
- Do not remove features in the name of separating validation. Preserve existing algorithm behavior: public API, input error conditions, tie handling, action probabilities, and log_prob.
- Docstrings describe actual responsibilities and validation scope. After refactoring, check semantic behavior and existing regression tests.

## Change procedure
- First check the local repo's source, call sites, tests, and applicable AGENTS.md.
- Before editing files, report differences between the existing design and the contracts above, and the impact of the change. Do not treat target contracts as guarantees of the current implementation.
- Preserve existing features and compatibility as much as possible. When changing return types or file paths, review the impact on Runner, Learner, TargetGenerator, UpdateRule, examples, public imports, and checkpoints together.
- After implementation changes, run related unit tests and existing regression tests, and report results and reasons for anything not run.
- This request is limited to analysis and organizing AGENTS.md. Do not modify implementation files before user approval.
- If a root AGENTS.md already exists, do not overwrite it; propose a merge first.

## Verification
- From the project root, run `python -m pytest -q` for all contract unit tests and MLP compatibility regression tests.
- Example check: `python -m examples.quickstart`.
- FrozenLake check: `python -m examples.frozenlake_tabular_q`. Do not use sparse-reward success rate as a unit-test pass condition.
- CartPole check: `python -m examples.cartpole_dqn`. Report full training performance via the example; pytest verifies deterministic computations and short environment smoke tests.
- Gridworld DP check: `python -m examples.gridworld_dp`. Verifies, without environment steps, the Sutton reference V and optimal V from Policy/Value Iteration with NumPy.
- Gridworld MC check: `python -m examples.gridworld_mc`. Compares first/every-visit under the same uniform policy and reports RMSE versus DP over the 14 non-terminal states. Do not use monotone RMSE decrease as a pytest condition.
- Textbook MC Control check: `python -m examples.gridworld_mc_control`. Separate training reward from greedy evaluation and compare against the DP optimum of 5 steps. Do not use stochastic performance on a single seed as a pass condition.
- Off-policy MC check: `python -m examples.gridworld_off_policy_mc --seeds 7 11 19`. Compares Ordinary/Weighted IS against DP reference values for the fixed target. Use `--target-uniform` to check Weight=1 when b=pi.
- Off-policy MC Control check: `python -m examples.gridworld_off_policy_mc_control --seeds 7 11 19`. Separate evaluation of the exploratory behavior from the deterministic target, and report Q/C and the DP optimal path.
- Gridworld TD comparison: `python -m examples.gridworld_td --seeds 7 11 19`. Compares both MC modes and TD alpha=.01/.05/.1 on the same experience. Report RMSE per episode/step and per-seed mean and standard deviation; do not make any algorithm's superiority a pytest condition.

- SARSA comparison: `python -m examples.gridworld_sarsa --seeds 7 11 19`. SARSA and Q-learning with the same budget and settings are independent runs; the same seed does not mean the same experience. Separate exploratory performance from separate greedy evaluation.

## Git working rules
- Before working, check the branch and `git status`, and note existing modified, untracked, and staged state. Never delete or overwrite the user's existing changes.
- After working, run the full pytest and related examples and review passing changes. If they fail, report the cause and do not commit on your own.
- Explicitly stage only file paths related to this task. Do not use `git add .` or `git add -A`, and do not include unrelated existing changes.
- Never commit passwords, certificates, .env, large data, caches, or temporary work files.
- Use meaningful Conventional Commit messages and report the commit hash and final Git state. If you conflict with user changes, confirm before committing.
- Do not push without a request, and do not use destructive commands such as `--force` or `reset --hard`.
