#========================================================================================#
"""
	Cooperation

Module Cooperation: A high-resolution Iterated Prisoner's Dilemma (IPD) study using
reactive strategies S(p, q) of varying reciprocation (p) and forgiveness (q).

Research Question:
	In a mutating population of 50 IPD defectors initialized near AllD (p, q ≈ 0.075),
	how do increasing temptation T ∈ [5.0, 7.5] (with R=4, P=1, S=0) and mutation rate
	μ ∈ [0.005, 0.10] jointly alter (1) the evolutionary path in (p, q)-space and
	(2) the fraction of trials that escape defection into a high-cooperation niche (p > 0.5)
	after 600 mutation–selection cycles?

Authors: Azmi Rehman Khan & Abdullah Aamir, HSWT BI AP3, WS2026
"""
module Cooperation

using Random, LinearAlgebra, Statistics, DelimitedFiles, CairoMakie

export Players, novak!, simulate!, mutate!, set!, avgstrategy, behaviour, show, present, demo

#-----------------------------------------------------------------------------------------
# Module types:
#-----------------------------------------------------------------------------------------
mutable struct Players
	payoff::Matrix{Float64}				# 2×2 PD payoff matrix [R S; T P]
	strategies::Vector{Vector{Float64}}	# Reactive strategies [p, q] ∈ (0, 1)²
	x::Vector{Float64}					# Strategy frequencies on the probability simplex
	novak::Matrix{Float64}				# N×N expected long-term payoff matrix

	function Players(A::AbstractMatrix{<:Real}=[4.0 0.0; 5.0 1.0], nstrategies::Int=50)
		size(A) == (2, 2) || throw(ArgumentError("Payoff matrix A must be 2×2."))
		nstrategies >= 2 || throw(ArgumentError("nstrategies must be at least 2."))

		M = Float64.(A)
		R, S, T, P = M[1, 1], M[1, 2], M[2, 1], M[2, 2]
		(T > R > P > S) || throw(ArgumentError("Payoff matrix must satisfy T > R > P > S."))
		(2R > T + S) || throw(ArgumentError("Iterated PD requires 2R > T + S."))

		eps_margin = 1e-3
		strategies = [eps_margin .+ (1.0 - 2 * eps_margin) .* rand(2) for _ in 1:nstrategies]
		x = fill(1.0 / nstrategies, nstrategies)

		players = new(M, strategies, x, zeros(Float64, nstrategies, nstrategies))
		novak!(players)
		return players
	end
end

#-----------------------------------------------------------------------------------------
# Core matrix & dynamics methods:
#-----------------------------------------------------------------------------------------
function novak!(players::Players)
	R, S, T, P = players.payoff[1, 1], players.payoff[1, 2], players.payoff[2, 1], players.payoff[2, 2]

	strat_mat = reduce(hcat, players.strategies)
	p = vec(strat_mat[1, :])
	q = vec(strat_mat[2, :])
	r = p .- q

	denom = 1.0 .- (r * r')
	s = clamp.((r * q' .+ q) ./ denom, 0.0, 1.0)

	players.novak = R .* (s .* s') .+
					S .* (s .* (1.0 .- s')) .+
					T .* ((1.0 .- s) .* s') .+
					P .* ((1.0 .- s) .* (1.0 .- s'))
	return players.novak
end

function simulate!(players::Players, ngenerations::Int=80; dt::Float64=0.4)
	A = players.novak
	x = copy(players.x)

	for _ in 1:ngenerations
		f1 = A * x
		k1 = x .* (f1 .- dot(x, f1))

		x_mid = max.(x .+ 0.5 * dt .* k1, 0.0)
		s_mid = sum(x_mid)
		x_mid = s_mid > 0.0 ? (x_mid ./ s_mid) : fill(1.0 / length(x), length(x))

		f2 = A * x_mid
		k2 = x_mid .* (f2 .- dot(x_mid, f2))

		x = max.(x .+ dt .* k2, 0.0)
		s_new = sum(x)
		x = s_new > 0.0 ? (x ./ s_new) : fill(1.0 / length(x), length(x))
	end

	players.x = x
	return players.x
end

# Fix 1: Fractional/probabilistic mutation (no staircase stripes!)
function mutate!(players::Players, mu::Float64=0.01)
	(0.0 <= mu < 1.0) || throw(ArgumentError("mu must satisfy 0.0 <= mu < 1.0."))
	mu == 0.0 && return players.x

	n = length(players.x)
	exact_mut = mu * n
	nmut = floor(Int, exact_mut) + (rand() < (exact_mut - floor(exact_mut)) ? 1 : 0)
	nmut = clamp(nmut, 0, n - 1)
	nmut == 0 && return players.x

	weakest = sortperm(players.x)[1:nmut]
	eps_margin = 1e-3
	players.strategies[weakest] = [eps_margin .+ (1.0 - 2 * eps_margin) .* rand(2) for _ in 1:nmut]
	players.x[weakest] .= max(players.x[weakest[1]], 5e-3 / n)
	players.x ./= sum(players.x)

	novak!(players)
	return players.x
end

function set!(players::Players, strategy::AbstractVector{<:Real}, epsilon::Float64=0.025)
	nstrategies = length(players.x)
	base = Float64.(strategy)
	players.strategies = map(1:nstrategies) do _
		strat = base .+ epsilon .* (2.0 .* rand(2) .- 1.0)
		clamp.(strat, epsilon, 1.0 - epsilon)
	end
	players.x .= 1.0 / nstrategies
	novak!(players)
	return players
end

function avgstrategy(players::Players)
	return reduce(hcat, players.strategies) * players.x
end

function moving_avg(v::Vector{Float64}, win::Int=9)
	n = length(v)
	half = win ÷ 2
	return [mean(v[max(1, i - half):min(n, i + half)]) for i in 1:n]
end

#-----------------------------------------------------------------------------------------
# Poster presentation methods (clean for any grid size, including 100×100):
#-----------------------------------------------------------------------------------------
function present(
	histories::Dict{Tuple{Int, Int}, Vector{Vector{Float64}}},
	T_sorted::Vector{Float64},
	mu_sorted::Vector{Float64},
	escape_grid::Matrix{Float64},
	final_p_grid::Matrix{Float64},
	trial_ps::Dict{Tuple{Int, Int}, Vector{Float64}};
	ntrials::Int=10,
	nMutations::Int=600,
	nGenerations::Int=80,
	dt::Float64=0.4,
	filename::String="CooperationInfoSheet.pdf"
)
	fig = Figure(
		fontsize=13,
		regular="Helvetica",
		size=(2040, 1240),
		figure_padding=(44, 44, 42, 42)
	)
	colgap!(fig.layout, 20)
	rowgap!(fig.layout, 14)

	present_title!(fig)
	present_context!(fig)
	present_problem!(fig)
	present_method!(fig, T_sorted, mu_sorted; ntrials=ntrials, nMutations=nMutations, nGenerations=nGenerations, dt=dt)
	present_results!(fig, T_sorted, mu_sorted, escape_grid, final_p_grid)
	present_implications!(fig)
	present_references!(fig)

	# Pick only 3 representative T indices & 2 representative mu indices for readable plots
	t_idxs = unique(round.(Int, range(1, length(T_sorted), length=5)))
	m_idxs = unique([1, length(mu_sorted)])
	palette = [:blue, :darkorange, :crimson]

	# Middle column: 2 trajectory panels (lowest & highest mu)
	mu_panels = GridLayout(fig[4:5, 2])
	colgap!(mu_panels, 14)
	axes_mu = Axis[]

	for (pidx, j) in enumerate(m_idxs)
		mu_val = round(mu_sorted[j]; digits=3)
		ax = Axis(mu_panels[1, pidx],
			title = "Trajectory: mu = $(mu_val)",
			xlabel = "Reciprocation (p)",
			ylabel = pidx == 1 ? "Forgiveness (q)" : "",
			backgroundcolor = (:green, 0.06)
		)
		for (cidx, i) in enumerate(t_idxs)
			T_val = round(T_sorted[i]; digits=2)
			traj = histories[(i, j)]
			ps = moving_avg(first.(traj), 9)
			qs = moving_avg(last.(traj), 9)
			col = palette[mod1(cidx, 3)]

			lines!(ax, ps, qs, color=col, linewidth=3.0, label="T=$(T_val)")
			scatter!(ax, [ps[1]], [qs[1]], color=col, marker=:circle, markersize=8)
			scatter!(ax, [ps[end]], [qs[end]], color=col, marker=:diamond, markersize=12,
				strokewidth=1.2, strokecolor=:black)
		end
		pidx == 1 && axislegend(ax, position=:lt, framevisible=true, backgroundcolor=(:white, 0.9))
		push!(axes_mu, ax)
	end
	linkxaxes!(axes_mu...)
	linkyaxes!(axes_mu...)

	# Right column: clean heatmap (no text spam!) + Colorbar + 2 histograms
	right_panels = GridLayout(fig[4:5, 3])
	rowgap!(right_panels, 18)

	heat_grid = GridLayout(right_panels[1, 1])
	nt, nm = length(T_sorted), length(mu_sorted)
	xt_pos = unique(round.(Int, range(1, nm, length=min(5, nm))))
	yt_pos = unique(round.(Int, range(1, nt, length=min(5, nt))))

	heat_ax = Axis(heat_grid[1, 1],
		title = "Escape Rate: Fraction with p > 0.5",
		xlabel = "Mutation Rate (mu)",
		ylabel = "Temptation (T)",
		xticks = (xt_pos, string.(round.(mu_sorted[xt_pos]; digits=3))),
		yticks = (yt_pos, string.(round.(T_sorted[yt_pos]; digits=2)))
	)

	hm = heatmap!(heat_ax, 1:nm, 1:nt, permutedims(escape_grid),
		colormap = :YlGnBu, colorrange = (0.0, 1.0))
	Colorbar(heat_grid[1, 2], hm, label = "Escape fraction")

	hist_grid = GridLayout(right_panels[2, 1])
	colgap!(hist_grid, 10)
	hist_axes = Axis[]
	hist_cols = [:slateblue, :coral]

	for (pidx, j) in enumerate(m_idxs)
		vals = Float64[]
		for i in 1:nt
			append!(vals, get(trial_ps, (i, j), Float64[]))
		end
		hax = Axis(hist_grid[1, pidx],
			title = "Final p (mu=$(round(mu_sorted[j]; digits=3)))",
			xlabel = "p",
			ylabel = pidx == 1 ? "Trials" : "",
			xticks = 0.0:0.5:1.0,
			backgroundcolor = (:green, 0.05)
		)
		hist!(hax, vals, bins=0.0:0.1:1.0, color=(hist_cols[mod1(pidx, 2)], 0.75),
			strokecolor=:black, strokewidth=0.8)
		vlines!(hax, [mean(vals)], color=:black, linestyle=:dash, linewidth=2.0)
		xlims!(hax, 0.0, 1.0)
		push!(hist_axes, hax)
	end
	linkyaxes!(hist_axes...)

	colsize!(fig.layout, 1, Relative(0.24))
	colsize!(fig.layout, 2, Relative(0.45))
	colsize!(fig.layout, 3, Relative(0.31))

	save(filename, fig)
	println("Saved poster to $(filename)")
	return fig
end

function present_title!(fig)
	Label(fig[1, 1:2], fontsize=21, halign=:left, color=:darkgreen, font=:bold,
		text = "Temptation (T) × Mutation (mu) in Cooperative Niche Construction"
	)
	Label(fig[2, 1:2], fontsize=14, halign=:left, color=:darkgreen, font=:italic,
		text = "High-resolution game dynamics study | Azmi Rehman Khan & Abdullah Aamir | HSWT, 2026"
	)
end

function present_context!(fig)
	Box(fig[1:2, 3], cornerradius=10, color=:darkgreen, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[1:2, 3], fontsize=11.5, halign=:left, padding=10, color=:white,
		text = "High-resolution IPD grid (T × mu) from near-AllD.\n" *
			"Tracks both (p, q) trajectories and the fraction\n" *
			"of trials escaping to high cooperation (p > 0.5)."
	)
end

function present_problem!(fig)
	Box(fig[3, 1], cornerradius=10, color=:royalblue4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[3, 1], fontsize=11.5, halign=:left, padding=10, color=:white,
		text = "Hypothesis:\n" *
			"High T = 7.5 blocks escape at low mu = 0.005\n" *
			"(keeping p < 0.35, q < 0.15), while higher\n" *
			"mu = 0.10 rescues niche escape (p > 0.5)."
	)
end

function present_method!(fig, T_sorted, mu_sorted; ntrials=10, nMutations=600, nGenerations=80, dt=0.4)
	Box(fig[3, 2:3], cornerradius=10, color=:royalblue4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[3, 2:3], fontsize=12, halign=:left, padding=10, color=:white,
		text = "Experimental Design & Method:\n" *
			"T ∈ [$(round(first(T_sorted), digits=2)), $(round(last(T_sorted), digits=2))] (n=$(length(T_sorted))) × " *
			"mu ∈ [$(round(first(mu_sorted), digits=3)), $(round(last(mu_sorted), digits=3))] (n=$(length(mu_sorted))), " *
			"R=4, P=1, S=0, N=50 strategies, $(ntrials) trials/cell.\n" *
			"Init near AllD (p, q ≈ 0.075); fractional mutate!(mu) + $(nGenerations) RK2 steps (dt=$(dt)) over $(nMutations) cycles."
	)
end

function present_results!(fig, T_sorted, mu_sorted, escape_grid, final_p_grid)
	Box(fig[4, 1], cornerradius=10, color=:firebrick4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[4, 1], fontsize=11.5, halign=:left, padding=10, color=:white,
		text = "Summary Escape Rate (p > 0.5):\n" *
			"• Overall mean: $(round(mean(escape_grid); digits=2))  (mean p: $(round(mean(final_p_grid); digits=2)))\n" *
			"• Min/Max cell: $(round(minimum(escape_grid); digits=2)) / $(round(maximum(escape_grid); digits=2))\n" *
			"• Low T, Low mu:  $(round(escape_grid[1, 1]; digits=2))\n" *
			"• Low T, High mu: $(round(escape_grid[1, end]; digits=2))\n" *
			"• High T, Low mu: $(round(escape_grid[end, 1]; digits=2))\n" *
			"• High T, High mu: $(round(escape_grid[end, end]; digits=2))"
	)
end

function present_implications!(fig)
	Box(fig[5, 1], cornerradius=10, color=:firebrick4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[5, 1], fontsize=11.5, halign=:left, padding=10, color=:white,
		text = "Implications:\n" *
			"Smooth fractional mutation removes integer\n" *
			"staircase artifacts and maps the exact T × mu\n" *
			"boundary between AllD traps and cooperative\n" *
			"niches (p > 0.5)."
	)
end

function present_references!(fig)
	Box(fig[6, 1:3], cornerradius=10, color=(:lime, 0.35), strokecolor=:darkgreen, strokewidth=2)
	Label(fig[6, 1:3], font="Times New Roman", fontsize=13, halign=:left, padding=10, color=:black,
		text = "Authors: Azmi Rehman Khan & Abdullah Aamir  |  " *
			"Refs: Laland (2024) New Scientist 264(3520): 26-29; Nowak (2006) Evolutionary Dynamics; " *
			"Puentedura (2007) Baldwin effect; Wilson & Wilson (2007) New Scientist 196(2628): 42-46."
	)
end

#-----------------------------------------------------------------------------------------
# Multi-threaded experiment driver with CSV backup:
#-----------------------------------------------------------------------------------------
function demo(
	ntrials::Int=10;
	T_values::Vector{Float64}=collect(range(5.0, 7.5, length=100)),
	mu_values::Vector{Float64}=collect(range(0.005, 0.10, length=100)),
	nMutations::Int=600,
	nGenerations::Int=80,
	dt::Float64=0.4,
	seed::Int=42,
)
	T_sorted = sort(T_values)
	mu_sorted = sort(mu_values)
	nt, nm = length(T_sorted), length(mu_sorted)

	escape_grid = zeros(nt, nm)
	final_p_grid = zeros(nt, nm)
	sd_p_grid = zeros(nt, nm)

	# Only store trajectories for the 3×2 representative points to save memory
	t_keep = unique(round.(Int, range(1, nt, length=5)))
	m_keep = unique([1, nm])
	histories = Dict{Tuple{Int, Int}, Vector{Vector{Float64}}}()
	trial_ps = Dict{Tuple{Int, Int}, Vector{Float64}}()
	lk = ReentrantLock()

	done = Threads.Atomic{Int}(0)
	println("Starting $(nt)×$(nm) grid ($(ntrials) trials/cell) on $(Threads.nthreads()) threads...")

	Threads.@threads for i in 1:nt
		T_val = T_sorted[i]
		Apd = [4.0 0.0; T_val 1.0]
		players = Players(Apd, 50)

		for j in 1:nm
			mu_val = mu_sorted[j]
			Random.seed!(seed + i * 1000 + j)
			keep_traj = (i in t_keep) && (j in m_keep)
			keep_hist = (j in m_keep)

			avghistory = keep_traj ? [zeros(2) for _ in 1:(nMutations + 1)] : Vector{Float64}[]
			trial_end_ps = zeros(ntrials)

			for t in 1:ntrials
				set!(players, [0.075, 0.075], 0.025)
				keep_traj && (avghistory[1] .+= avgstrategy(players))

				for mut in 1:nMutations
					mutate!(players, mu_val)
					simulate!(players, nGenerations; dt=dt)
					keep_traj && (avghistory[mut + 1] .+= avgstrategy(players))
				end
				trial_end_ps[t] = avgstrategy(players)[1]
			end

			escape_grid[i, j] = mean(trial_end_ps .> 0.5)
			final_p_grid[i, j] = mean(trial_end_ps)
			sd_p_grid[i, j] = ntrials > 1 ? std(trial_end_ps) : 0.0

			if keep_traj || keep_hist
				lock(lk) do
					keep_traj && (histories[(i, j)] = avghistory ./ ntrials)
					keep_hist && (trial_ps[(i, j)] = copy(trial_end_ps))
				end
			end
		end

		c = Threads.atomic_add!(done, 1) + 1
		if c == 1 || c % max(1, nt ÷ 10) == 0 || c == nt
			println("Progress: $(c) / $(nt) T-rows done")
		end
	end

	# Save raw CSV backups BEFORE plotting
	writedlm("escape_grid.csv", escape_grid, ',')
	writedlm("final_p_grid.csv", final_p_grid, ',')
	writedlm("sd_p_grid.csv", sd_p_grid, ',')
	println("Saved CSV backups: escape_grid.csv, final_p_grid.csv, sd_p_grid.csv")

	present(histories, T_sorted, mu_sorted, escape_grid, final_p_grid, trial_ps;
		ntrials=ntrials, nMutations=nMutations, nGenerations=nGenerations, dt=dt)
	return (escape_grid=escape_grid, final_p_grid=final_p_grid, sd_p_grid=sd_p_grid)
end

end # module Cooperation