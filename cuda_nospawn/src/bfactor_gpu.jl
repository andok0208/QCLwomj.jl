# --- bfactor_gpu.jl ---
""" linear coupling (velocity vector * nonadiabatic coupling vector) """
@inline function b_factor_gpu(u, ctx)
    T = eltype(u)
    @inbounds begin

    dE_dia = deltaE_dia_gpu(u, ctx)
    bfac = zero(T)
    for i in (1 + ctx.params.nmodc):ctx.params.nmod
        kappa_dh = (ctx.d_kappa[i, 3] - ctx.d_kappa[i, 2])/2
        bfac += ctx.d_wf[i, 3] * kappa_dh * u[2i-1]  # 2i-1 : index for p
    end

    if ctx.params.cmode
        bfac = ctx.d_wf[1, 3] * u[1] * dE_dia - u[2] * bfac
        bfac *= ( ctx.d_lambda[1, 1] / (dE_dia^2 + ctx.d_lambda[1, 1]^2 * u[2]^2) )/2
    elseif ctx.params.spinbo
        bfac *= -( ctx.d_E[4] / (dE_dia^2 + ctx.d_E[4]^2) )/2
    else
        bfac = zero(T)
    end

    end  # @inbounds
    return bfac
end

