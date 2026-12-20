# Certifying the same comparisons with fewer integer programs

This note concerns the **uniform** version of Algorithm 3 in [Khosravi and Huo](https://arxiv.org/abs/2609.32211). It uses the same looks, cumulative rejection rule and weak orders. It does not produce the enumerator's nonconvex rank sets or cover order-specific weights. The implementation targets the [pinned supplement](https://github.com/HamedKhosravi99/rank-confidence-sequences-supplement/tree/8977353477c93a29b2947f4560500e26e21061da/code/rcs), including the order of its constraint rows.

Write $n=M(M-1)$, $H=1/\alpha$ and $x_{ab}=[v_a\le v_b]$ for $a\ne b$, where equal scores are allowed. At look $s$ let $g_s=\sum_{a\ne b} x_{ab}(E_{ab,s}-H)$. Survivors have $g_s<0$ at **every** look so far. We want to prove that none have $x_{jl}=1$, or exhibit one that does. A single survivor can cover many queries. Every certified direction $a\to b$ in $D$ is strict, so a survivor has $v_a>v_b$. Strict transitive closure is therefore free, and a cycle proves that no order survives. The failed state is for signaling, never for announcing winners.

## Simultaneous bounds at one look

Use costs $C_{ab}$ bounded above by the actual scaled costs. The diagonal is zero. For each unordered pair charge a baseline
$$
b_{ab}=b_{ba}=\min(C_{ab},C_{ba},C_{ab}+C_{ba})
$$
when no direction is known. A strict comparison in $D$ instead fixes the cost of the opposite orientation. Let $B=\frac12\sum b_{ab}$. For a possible strict orientation $a<b$ in the weak order, set $\Delta_{ab}=C_{ab}-b_{ab}\ge0$. Set it to zero also on impossible strict orientations, which are never required by a feasible case below. Thus $B$ charges each pair's minimum cost, and $\Delta$ measures the additional cost of forcing a strict comparison. Ties are crucial when both orientations have negative costs.

Take transitively closed, acyclic $D$ and a query $j\ne l$ outside $D$. Set $A=\{j\}\cup\{a:j\to a\}$ and $Z=\{l\}\cup\{b:b\to l\}$. These sets are disjoint. Under $v_j\le v_l$ every member of $A$ is below every member of $Z$, strictly except possibly at $(j,l)$. Charge
$$
P=B+\sum_{a\in A,b\in Z}\Delta_{ab}.
$$
For $m$ outside the two sets write $p_m=\sum_{a\in A}\Delta_{am}$ and $q_m=\sum_{b\in Z}\Delta_{mb}$. If $v_j<v_l$, then $v_j<v_m$ or $v_m<v_l$. Hence the strict case costs at least
$$
P+\sum_{m\notin A\cup Z}\min(p_m,q_m).
$$
If $v_j=v_l$, add $C_{lj}$ to $P$. Now $m$ can also coincide with both endpoints. This costs $p_m+q_m+C_{mj}+C_{lm}$ above baseline, by accounting for the two extra orientations of the ties. Drop that option if $m\to j$ or $l\to m$, and drop the entire tied case if $l\to j$. All pairs charged for different outsiders are disjoint. Ignoring other impossibilities can only weaken the minimum. This proves `_bounds`. With $R=I+D$ the arrays $R\Delta$, $\Delta R$ and $R\Delta R$ give all sums. The remaining work is cubic in $M$. Vectorization currently also uses cubic temporary space.

Any strict lower bound exceeding the scaled tolerance certifies the query. A single wealth of at least $nH$ suffices by itself, even at equality. Iterate after taking closure. The proof applies inductively because the previous conclusions hold for every survivor.

## Paying for transitivity violations

`_fix` sets impossible coordinates to zero, their reversals to one and $x_{jl}=1$. The same two-cone implication holds for any set of already proved comparisons, even without closure. A contradiction between fixed zeros and ones proves infeasibility. Otherwise replace the fixed costs by their known contribution. In each remaining unordered pair with two positive costs charge their minimum once and subtract it from both. This is a lower bound since at least one orientation is present. Write the rest as
$$
-\sum N_{ab}+\sum P_{ab}x_{ab}+\sum N_{ab}(1-x_{ab})
$$
using the positive and negative parts of the reduced costs. Assigning a positive penalty to setting a fixed zero or omitting a fixed one costs nothing on feasible orders.

For distinct $a,m,b$, transitivity gives $x_{ab}+(1-x_{am})+(1-x_{mb})\ge1$. Subtract the same nonnegative amount from the three associated penalty accounts, without overdrawing any, and raise the lower bound by this amount. `_pack` does this greedily. While spending from $P_{ab}$ the accounts $N_{am},N_{mb}$ are disjoint for different usable $m$, since the diagonals have no credit. Cumulative truncation keeps the total within $P_{ab}$. Stopping early on a sufficient bound is safe.

## Using an LP solver for suggestions

Choose a subset of actual looks. Let $c_s$ be integer lower costs at a common scale, $w_s$ any nonnegative integer weights of positive sum $W$, and $Ax\le b$ any subset of valid order inequalities. Use $-x_{ab}-x_{ba}\le-1$ and $x_{ab}+x_{bc}-x_{ac}\le1$. For any nonnegative integer vector $z$, put $r=\sum_s w_s c_s + A^\top z$. For a feasible order with coordinates fixed in $O$ and $Z$ at one and zero,
$$
 W\max_s (c_s^\top x)\ \ge\ \sum_s w_s c_s^\top x\ \ge\
 -z^\top b+\sum_{i\in O}r_i+\sum_{i\notin O\cup Z}\min(0,r_i).
$$
Only the last expression is used to certify a node. Multiplier quality affects speed. Dual feasibility, the relaxation optimum, solver status and feasibility within solver tolerances are not proofs. The implementation adds violated cuts and historical looks lazily. A node may branch on a free bit. Both children must be excluded to exclude the node. A proposed witness from either child is checked globally, so it can resolve the query even if it does not belong to the proposing child.

## Checking survivors

An integer or real level vector defines a weak order by comparison. Guesses come from tied levels, empirical orders, moving endpoints, splitting rankings and rounding fractional solutions. The floating point prescreen may discard good guesses. Every accepted fast witness contains the desired pair and passes an integer upper-cost test at **all** earlier looks and the current look. Cached witnesses need only pass the new look. The reference ILP fallback retains the supplement's own floating point checks, including its own tolerance and solver guarantees. In particular, a validation with no fallbacks does not validate the numerical behavior of the ILP on arbitrary inputs.

`FastExactCertifier(m, alpha, fallback=False)` abstains when the search budget runs out. The `uncertain` mask is per look and counts only undecided directions still uncovered after closure. With fallback enabled, the supplement can itself abstain near a decision boundary. The cumulative counter counts attempts, including repeat looks. A surviving witness is evidence against certification at that look. An abstention says less. For a history with no undecided directions and only fast decisions, these bounds characterize the exact uniform set for the supplied capped wealths.

## Arithmetic scope

The comparison starts from the actual binary64 values returned by the supplement's capped exponential and its binary64 $H$. It does not enclose analytic errors in logs, exponentials or data. In real arithmetic capping a term at any value at least $nH$ preserves decisions. The upstream routine adds a small positive increment on the log scale. The accelerated path checks $0\le E\le 2nH$ off the diagonal.

With $S=2^q$, use $C=\lfloor SE\rfloor-\lceil SH\rceil$. Then $C\le S(E-H)\le C+2$. Use the lower endpoint for excluding orders, and the upper for accepting them. Integer thresholds use the ceiling of the scaled nonnegative tolerance. Integer comparisons to zero with a nonzero margin are conservative. A power-of-two shift is exact except at floating range limits. The scale keeps these costs far below overflow. Downward underflow of an exceptionally small nonnegative wealth cannot change its floor. The default relative tolerance is $10^{-9}$. The near-threshold tests explicitly allow abstention.

Here is a sufficient range for the main integer bounds on a 64-bit NumPy build, $2\le M\le 1024$, with the default tolerance. This covers the arithmetic, not a promise of memory or runtime at the upper end. Let $U=2^{58}/n^2\ge2^{18}$. The exponent choice makes $SH<U$. Each cost lies between $-2U$ and $2nU$, a baseline has magnitude at most $2nU$, and $0\le\Delta\le4nU$. The baseline sum has magnitude at most $n^2U$. Each cone sum and each sum of outsider charges from one side uses at most $n$ off-diagonal terms, hence at most $4n^2U$. The tie option is bounded below by $-4U$ per outsider and is minimized with the cut. Even the unminimized intermediate triple has magnitude at most $8n^2U+4nU$. Adding these bounds stays below $2^{63}$. In packing, all positive penalty credits together are at most $2n^2U$, and each credit is spent at most once.

For multiple LP looks divide the scale by $2^{16}$ and limit $W$ to $2\cdot 2^{16}$. The total absolute mixed cost is then at most $4n^2U$. The floating precheck limits the sum of nonnegative integer multipliers to less than $2^{58}$ before casting. Even allowing a factor two for floating summation gives a total below $2^{59}$ (fewer than $2^{31}$ summands, binary64 round-to-nearest). Each constraint has at most three unit coefficients and a unit right side. Thus even the sum of absolute values used in the final bound is below $4\cdot2^{58}+4\cdot2^{59}<2^{63}$. The scale analysis assumes standard NumPy integer operations and the specified constraint layout. Recheck these assumptions when porting the code or changing the weighting scheme.
