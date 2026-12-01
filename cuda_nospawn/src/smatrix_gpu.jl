# --- smatrix_gpu.jl ---
# contains:
#   function smat_c_gpu
#   function todia_kernel!
#   function toadia_gpu!
#   function deltaE_dia_gpu
#   function Epot_ad_gpu
#   function deltaE_ad_gpu

""" S-matrix for two level coupling """
@inline function smat_c_gpu(f, d_lambda, d_E, d_kappa, is_adiab, params)
    T = eltype(d_E)

    dE_dia = deltaE_dia_gpu(f, d_E, d_kappa, params)

    if params.cmode
        lQ = d_lambda[1, 1] * f[2]
        sgn_c = lQ >= zero(T) ? one(T) : -one(T)
        W = sqrt(dE_dia^2 + lQ^2)
    elseif params.spinbo
        sgn_c = one(T)
        W = sqrt(dE_dia^2 + d_E[4]^2)
    end

    # Koeppel et al. Adv. Chem. Phys. 57, 103 (1984)
    sqrtwo = sqrt(T(2))
    s1 = (one(T) / sqrtwo) * sqrt(one(T) + dE_dia / W) * sgn_c  # S11
    s2 = (one(T) / sqrtwo) * sqrt(one(T) - dE_dia / W)          # S12
    s3 = -s2                                                    # S21
    s4 =  s1                                                    # S22

    if is_adiab
        s2, s3 = s3, s2
    end
    return (s1, s2, s3, s4)
end

""" convert Rho_W (electronic density matrix) from adiabatic to diabatic rep. """
function todia_kernel!(
    d_pdf_step1, d_pdf_step2, d_f, d_Rho, d_dm_on, d_E, d_lambda, d_kappa, nran, params
)
    itraj = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if itraj > nran; return; end

    T = eltype(d_f)
    czero = zero(Complex{T})

    dmo = d_dm_on[itraj]
    rho_val = d_Rho[itraj]

    r1, r2, r3, r4 = czero, czero, czero, czero
    if dmo == 1
        r1 = rho_val
    elseif dmo == 2
        r2 = rho_val
    elseif dmo == 3
        r3 = rho_val
    elseif dmo == 4
        r4 = rho_val
    end

    is_adiab = true
    s1, s2, s3, s4 = smat_c_gpu((@view d_f[:, itraj]), d_lambda, d_E, d_kappa, is_adiab, params)

    r1_new = r1 * s1 * s1 + (r2 + r3) * s1 * s3 + r4 * s3 * s3
    r4_new = r1 * s2 * s2 + s2 * s4 * (r2 + r3) + r4 * s4 * s4

    d_pdf_step1[itraj] = real(r1_new)
    d_pdf_step2[itraj] = real(r4_new)

    return nothing
end

""" convert electronic density matrix from diabatic to adiabatic rep. """
@inline function toadia_gpu!(
    d_f, itraj, r1, r2, r3, r4, is_adiab, d_E, d_lambda, d_kappa, params
)
    if is_adiab  # already adiabatic
        return r1, r2, r3, r4, true
    end

    s1, s2, s3, s4 = smat_c_gpu((@view d_f[:, itraj]), d_lambda, d_E, d_kappa, is_adiab, params)

    # (S+) * (Rho) * (S)
    new_r1 = r1*s1*s1 + (r2+r3)*s1*s3 + r4*s3*s3
    new_r2 = r1*s1*s2 + r2*s1*s4 + r3*s3*s2 + r4*s4*s3
    new_r3 = r1*s1*s2 + r2*s3*s2 + r3*s1*s4 + r4*s3*s4
    new_r4 = r1*s2*s2 + s2*s4*(r2+r3) + r4*s4*s4

    return new_r1, new_r2, new_r3, new_r4, true
end

""" half the energy difference of diabatic surfaces """
# multiple dispatch for use in b_factor_gpu(), calc_phase_gpu(), derivpx_gpu()
#@inline function delta_E_gpu(u, ctx)
@inline function deltaE_dia_gpu(u, ctx)
    T = eltype(u)
    dE_dia = (ctx.d_E[3] - ctx.d_E[2])/2
    @inbounds for i in (1 + ctx.params.nmodc):ctx.params.nmod
        kak = (ctx.d_kappa[i, 3] - ctx.d_kappa[i, 2])/2
        dE_dia += kak * u[2i]  # 2i : index for x
    end
    return dE_dia
end

# multiple dispatch for use in toadia_gpu() and todia_kernel!()
#@inline function delta_E_gpu(f, d_E, d_kappa, params)
@inline function deltaE_dia_gpu(f, d_E, d_kappa, params)
    T = eltype(f)
    dE_dia = (d_E[3] - d_E[2])/2
    @inbounds for i in (1 + params.nmodc):params.nmod
        kak = (d_kappa[i, 3] - d_kappa[i, 2])/2
        dE_dia += kak * f[2i]  # 2i : index for x
    end
    return dE_dia
end

""" adiabatic potential energy surface of istate """
@inline function Epot_ad_gpu(u, dE_dia, ctx, istate)
    T = eltype(u)
    @inbounds begin

    e_quad = zero(T)
    for i in 1:ctx.params.nmod
        e_quad += ctx.d_wf[i, 3] * u[2i]^2  # 2i : index for x
    end

    # linear coupling (shift) term (after coupling mode nmodc)
    e_shift = zero(T)
    for i in (1 + ctx.params.nmodc):ctx.params.nmod
        e_shift += (ctx.d_kappa[i, 3] + ctx.d_kappa[i, 2]) * u[2i]
    end

    # average energy
    e_ave = (ctx.d_E[3] + ctx.d_E[2] + e_quad + e_shift)/2

    # off-diagonal coupling term
    if ctx.params.cmode
        e_split = dE_dia^2 + (ctx.d_lambda[1, 1] * u[2])^2
    elseif ctx.params.spinbo
        e_split = dE_dia^2 + ctx.d_E[4]^2
    end

    end  # @inbounds

    if istate == 1
        return e_ave - sqrt(e_split)
    elseif istate == 2
        return e_ave + sqrt(e_split)
    else
        return zero(T)  # for error handling
    end
end


""" adiabatic potential energy difference """
@inline function deltaE_ad_gpu(u, ctx)
    T = eltype(u)

    dE_dia = deltaE_dia_gpu(u, ctx)
    # off-diagonal coupling term
    if ctx.params.cmode
        e_split = dE_dia^2 + (ctx.d_lambda[1, 1] * u[2])^2
    elseif ctx.params.spinbo
        e_split = dE_dia^2 + ctx.d_E[4]^2
    end

    return 2sqrt(e_split)
end

