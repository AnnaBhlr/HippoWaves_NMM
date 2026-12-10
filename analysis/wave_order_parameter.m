function OP = wave_order_parameter(fieldact, s, K, nPerm)
%WAVE_ORDER_PARAMETER  Spatially-resolved travelling-wave order parameter.
%
%   OP = WAVE_ORDER_PARAMETER(fieldact, s) computes, for field activity
%   fieldact (T timepoints x N nodes) with 1-D spatial coordinate s
%   (N x 1, mm), the K-dependent order parameter suggested by Reviewer 2:
%
%       R(K,t) = | (1/N) sum_j exp( i*(theta_j(t) - K*s_j) ) |
%
%   where theta_j(t) is the instantaneous (Hilbert) phase computed EXACTLY
%   as in compute_coherence.m / getVelocityHippocampus.m (de-meaned field
%   activity, analytic signal). The classic Kuramoto order parameter is
%   retained unchanged as the K = 0 term (OP.R) - this function ADDS the
%   spatial measure, it does not replace R.
%
%   COORDINATE / SIGN CONVENTION (important):
%   s must be the geodesic long-axis coordinate with s = 0 at the HEAD
%   and s increasing towards the TAIL: s_j = max(d_j) - d_j, where d_j is
%   the geodesic distance from the tail reference vertex (index 377 in
%   MATLAB / 376 in the Python simulation scripts) - the same field that
%   generated the model's parameter gradients. Load it from
%   geodesic_coordinate_hippo.csv (column 2), produced by
%   export_geodesic_coordinate.py. With this convention (verified
%   numerically on synthetic plane waves on the actual mesh coordinate):
%       K* < 0  -> head phase-leads -> wave propagates A -> P (head->tail)
%       K* > 0  -> tail phase-leads -> wave propagates P -> A (tail->head)
%       K* ~ 0  -> global synchrony (infinite wavelength)
%   Wavelength lambda = 2*pi/|K*| (mm, since s is in mm and K in rad/mm).
%
%   K GRID (default, rationale): empirical/simulated wavelengths are
%   ~0.3-1 m -> |K| ~ 0.006-0.021 rad/mm, i.e. only 0.3-1.1 rad of phase
%   across the L ~ 54 mm long axis, so the grid must be FINE near zero
%   (step 5e-4 rad/mm << 2*pi/L). The range +/-0.3 rad/mm (lambda = 21 mm,
%   well below hippocampal scale) generously exceeds the steepest phase
%   gradients observed at Delta-p = +/-10 %, so no realistic wave falls
%   outside it. Wavelengths with |K| below one grid step are reported as
%   synchrony (lambda = Inf). Note the interpretive floor: waves with
%   lambda >> 2*pi*L are operationally indistinguishable from synchrony
%   on a structure of length L.
%
%   OP = WAVE_ORDER_PARAMETER(fieldact, s, K) uses a custom K grid
%   (row vector, rad/mm; include negative values for direction).
%   OP = WAVE_ORDER_PARAMETER(fieldact, s, K, nPerm) additionally
%   estimates a finite-N null (nPerm node-permutations of the phases,
%   destroying spatial order while preserving the phase distribution):
%   OP.null95 is the 95th percentile of max_K R(K,t) under the null, the
%   reference for "K* significantly different from 0".
%
%   Returns struct OP with fields:
%       K       (1 x nK)  wavenumber grid, rad/mm
%       RK      (T x nK)  R(K,t)
%       R       (T x 1)   classic Kuramoto order parameter (K = 0)
%       Rwave   (T x 1)   max over K (and K = 0) of R(K,t)
%       Kstar   (T x 1)   maximising K (0 when the K = 0 term wins)
%       lambda  (T x 1)   2*pi/|Kstar| in mm (Inf at synchrony)
%       null95  (scalar)  permutation null (only if nPerm given)
%
%   Requires only core MATLAB + hilbert (Signal Processing Toolbox,
%   already used by the existing pipeline).

    if nargin < 3 || isempty(K)
        K = -0.3:5e-4:0.3;                 % rad/mm; see header for rationale
    end
    K = K(:).';
    s = s(:);
    N = size(fieldact, 2);
    assert(numel(s) == N, 'fieldact columns must match length of s');

    % instantaneous phases, identical to compute_coherence.m
    yphase = angle(hilbert(bsxfun(@minus, fieldact, mean(fieldact, 1))));
    Z = exp(1i * yphase);                  % T x N phasors

    % R(K,t) via one matrix product: E(j,k) = exp(-i*K_k*s_j)
    E = exp(-1i * (s * K));                % N x nK
    RK = abs(Z * E) / N;                   % T x nK
    R  = abs(mean(Z, 2));                  % classic order parameter (K = 0)

    [Rk, imax] = max(RK, [], 2);
    OP.K      = K;
    OP.RK     = RK;
    OP.R      = R;
    OP.Rwave  = max(R, Rk);
    OP.Kstar  = K(imax).';
    OP.Kstar(R >= Rk) = 0;                 % K = 0 (synchrony) wins
    dK = K(2) - K(1);
    OP.lambda = 2*pi ./ abs(OP.Kstar);
    OP.lambda(abs(OP.Kstar) <= dK) = Inf;  % below grid resolution

    if nargin >= 4 && ~isempty(nPerm) && nPerm > 0
        rng(1);
        nulls = [];
        for perm = 1:nPerm
            Zp = Z(1:25:end, randperm(N)); % subsampled frames suffice
            nulls = [nulls; max(max(abs(Zp * E) / N, [], 2), ...
                                abs(mean(Zp, 2)))]; %#ok<AGROW>
        end
        OP.null95 = prctile(nulls, 95);
    end
end
