"""Grey Levermore-Pomraning FLD for the conservative moving CSM heat source.

The transported variable q=a**4 e and the normalizations are those of
csm_conservative. Interior fluxes are signed, since heat from a source
embedded in the grid can also travel inwards. See Takei et al. (2022),
arXiv:2109.05871, Eqs. (17)-(18) for the continuum closure.
"""
import numba
import numpy as np

from transfit.exceptions import NonPhysicalModelError


@numba.njit(cache=True, inline="always")
def _reduced_flux(r):
    return r*(2.+r)/(6.+r*(3.+r))


@numba.njit(cache=True)
def _surface_ratio(tau):
    """Solve c E_b = F_FLD across the outer half cell, tau >= 0.

    With donor energy E_N, z=E_b/E_N satisfies z=phi((1-z)/tau).
    The equation is monotone. Bisection on t=1-z avoids subtracting two
    nearly equal densities in thin cells. Return phi for thick-cell accuracy.
    """
    if tau == 0.:
        return 1.
    low, high = 0., 1.
    for _ in range(55):
        t = .5*(low+high)
        if _reduced_flux(t/tau) > 1.-t:
            high = t
        else:
            low = t
    return _reduced_flux(.5*(low+high)/tau)


@numba.njit(cache=True, inline="always")
def _face(left, right, tau, g):
    """Return the signed luminosity, its two Jacobian weights and |F|/(c E_up).

    tau is the optical depth between cell centres. Using the higher energy
    (donor) for E_face gives upwind streaming in either direction. g is the
    unlimited diffusion conductance including face area. The Jacobian gives
    the flux itself as gl*left - gr*right by degree-one homogeneity.
    """
    up = max(left, right)
    r = (abs(left-right)/up)/tau if up > 0. else 0.
    den = 6.+r*(3.+r)
    lam = (2.+r)/den
    # d(phi)/dR and phi-R*d(phi)/dR, without subtractive cancellation.
    deriv = (12.+r*(12.+r))/(den*den)
    down = 3.*g*deriv
    donor = down + 3.*g*tau*(r*r/den)*(r*(4.+r)/den)
    gl, gr = (donor, down) if left >= right else (down, donor)
    return 3.*g*lam*(left-right), gl, gr, r*lam


@numba.njit(cache=True)
def _residual(q, trial, alpha, rhs, volume, g, optical, a, boundary, step):
    """L1 norm of the finite-volume energy residual along a Newton step."""
    incoming = norm = 0.
    left = (1.-alpha)*q[0] + alpha*trial[0]
    for i in range(len(q)):
        if i+1 < len(q):
            right = (1.-alpha)*q[i+1] + alpha*trial[i+1]
            outgoing = _face(left, right, optical[i]/(a*a), g[i])[0]
        else:
            right = 0.
            outgoing = boundary*left
        norm += abs(volume[i]*left + step*(outgoing-incoming) - rhs[i])
        left, incoming = right, outgoing
    return norm


@numba.njit(cache=True)
def _stage(rhs, guess, result, volume, g, optical, a, boundary, step, ratio):
    """Newton solve for V q + step * div(F(q)) = rhs, with no flux at x=1.

    Eliminate the tridiagonal Jacobian in conservative form to keep the
    diagonal contribution V even when a cell is optically very stiff.
    """
    n = len(result)
    result[:] = guess
    for iteration in range(1, 201):
        # A moving extremum can reverse a streaming flux. If a warm start
        # stalls, restart with the isotropic Jacobian and iterate the same FLD law.
        if iteration == 12:
            result[:] = 0.
            guess[:] = 0.
        scale = 0.
        change = 0.
        sink = carry = 0.
        left = result[0]
        for i in range(n):
            if i < n-1:
                right = result[i+1]
                _, gl, gr, _ = _face(left, right, optical[i]/(a*a), g[i])
            else:
                right, gl, gr = 0., boundary, 0.
            diag = volume[i]+sink
            lower = step*gl
            inv = 1./(diag+lower)
            ratio[i] = step*gr*inv
            result[i] = (rhs[i]+carry)*inv
            carry = lower*result[i]
            sink = diag*ratio[i]
            left = right
        for i in range(n-2, -1, -1):
            result[i] += ratio[i]*result[i+1]
        for i in range(n):
            if result[i] < 0. or not np.isfinite(result[i]):
                return -iteration
            scale = max(scale, result[i])
            change = max(change, abs(result[i]-guess[i]) - 2.e-9*result[i])
        if change <= 1.e-20*scale + 1.e-295:
            guess[:] = result
            return iteration
        if iteration != 12:
            # Backtrack in the integrated energy norm. Below its roundoff
            # floor use a full Newton step to resolve the fainter cells.
            norm = _residual(guess, result, 0., rhs, volume, g, optical, a, boundary, step)
            norm += 1.e-13*np.sum(np.abs(rhs))
            alpha = 1.
            while (alpha > 1.e-12 and
                   _residual(guess, result, alpha, rhs, volume, g, optical, a, boundary, step) > norm):
                alpha *= .5
            if 1.e-12 < alpha < 1.:
                for i in range(n):
                    result[i] = (1.-alpha)*guess[i] + alpha*result[i]
        guess[:] = result
    return -200


@numba.njit(cache=True)
def _diffuse_fld(dy, a, volume, g, optical, tau_half, stream, deposition,
                 history, sample, interaction_retry, iterations, max_reduced, substeps):
    """Crank-Nicolson, with two backward Euler half steps at shock exit
    and on rejected CN steps. Refine only a failed implicit interval and
    restart from its original energy. Never switch to unlimited diffusion.
    """
    offsets, lo, hi, heat, right = deposition
    end = len(offsets)-1
    q = np.zeros_like(volume)
    tmp = np.empty_like(q)
    new = np.empty_like(q)
    mid = np.empty_like(q)
    rhs = np.empty_like(q)
    ratio = np.empty_like(q)
    source = np.empty_like(q)
    faces = np.zeros(len(q)+1)
    stored = np.zeros_like(dy)
    surface = np.zeros_like(dy)
    injected = np.zeros_like(dy)
    escaped = np.zeros_like(dy)
    pdv = np.zeros_like(dy)
    retry = np.zeros(len(dy)-end, dtype=np.bool_)
    exit_q = np.zeros_like(q)
    for k in range(len(dy)):
        dt = dy[k]
        a0, a1 = a[k], a[k+1]
        z = _surface_ratio(tau_half/(a1*a1))
        b1 = stream*z/(a1*a1)
        source[:] = 0.
        if k < end:
            for j in range(offsets[k], offsets[k+1]):
                source[lo[j]] += heat[j]-right[j]
                source[hi[j]] += right[j]
                injected[k] += heat[j]
        old_energy = stored[k-1] if k else 0.
        half = k == end
        if not half:
            for i in range(len(q)):
                rhs[i] = volume[i]*q[i] + source[i] + .5*dt*a0*(faces[i]-faces[i+1])
            tmp[:] = q
            it = _stage(rhs, tmp, new, volume, g, optical, a1, b1, .5*dt*a1, ratio)
            iterations[k] += abs(it)
            if it < 0:
                half = True
                if k >= end:
                    retry[k-end] = True
                else:
                    interaction_retry[k] = True
        if half:
            # Reuse the same integrated source, including for implicit retries.
            # Work follows from V*(q1-q0) = source - dt*a1*L1.
            for count in (2, 4, 8, 16, 32):
                mid[:] = q
                loss = work = 0.
                prev = a0
                for sub in range(1, count+1):
                    am = a0 + (a1-a0)*(sub/count)
                    bm = stream*_surface_ratio(tau_half/(am*am))/(am*am)
                    rhs[:] = volume*mid + source/count
                    tmp[:] = mid
                    it = _stage(rhs, tmp, new, volume, g, optical, am, bm, dt*am/count, ratio)
                    iterations[k] += abs(it)
                    if it < 0:
                        break
                    loss += dt/count*bm*new[-1]
                    work += (am-prev)*np.dot(volume, mid)/(prev*am)
                    prev = am
                    mid[:] = new
                if it > 0:
                    substeps[k] = count
                    break
            if it < 0:
                return injected, stored, surface, escaped, pdv, exit_q, retry, k
            escaped[k], pdv[k] = loss, work
        else:
            escaped[k] = dt*(a0*faces[-1] + a1*b1*new[-1])/(a0+a1)
            pdv[k] = (a1-a0)*(old_energy + np.dot(volume, new)/a1)/(a0+a1)
        q, new = new, q
        stored[k] = np.dot(volume, q)/a1
        faces[-1] = surface[k] = b1*q[-1]
        for i in range(len(g)):
            f, _, _, reduced = _face(q[i], q[i+1], optical[i]/(a1*a1), g[i])
            faces[i+1] = f
            max_reduced[k] = max(max_reduced[k], reduced)
        if k+1 == end:
            exit_q[:] = q
        if sample is not None and k < end:
            j, w, out = sample
            out[k] = (1.-w[k])*faces[j[k]] + w[k]*faces[j[k]+1]
        if history is not None:
            history[k+1, 1:-1] = q/a1**4
            history[k+1, 0] = history[k+1, 1]
            history[k+1, -1] = history[k+1, -2]*z
    return injected, stored, surface, escaped, pdv, exit_q, retry, -1


def transport(sc, edges, x, slope, dy, a, volume, face, deposition, hist,
              target, interaction_retry):
    """Prepare fixed geometry. Column densities scale as a**-2."""
    outer = edges[-1]
    optical = sc["tau_in"]*edges[1:-1]**(-slope)*np.diff(x[1:-1])
    tau_half = sc["tau_in"]*outer**(-slope)*(outer-x[-2])
    stream = 3.*sc["tau_in"]*outer**4
    sample = None
    if target is not None:
        j = np.clip(np.searchsorted(edges, target, side="right")-1, 0, len(edges)-2)
        w = (target-edges[j])/(edges[j+1]-edges[j])
        sample = (j, w, np.zeros_like(target))
    iterations = np.zeros(len(dy), dtype=np.int32)
    reduced = np.zeros(len(dy))
    substeps = np.ones(len(dy), dtype=np.int32)
    *state, failed = _diffuse_fld(
        dy, a, volume, face, optical, tau_half, stream, deposition, hist, sample,
        interaction_retry, iterations, reduced, substeps)
    if failed >= 0:
        raise NonPhysicalModelError(f"CSM FLD Newton iteration failed at step {failed}.")
    details = dict(fld_iterations=iterations, fld_max_flux_fraction=reduced, fld_substeps=substeps)
    return state, sample, _surface_ratio(tau_half), details

