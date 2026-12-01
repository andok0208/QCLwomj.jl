# --- derivpx_gpu.jl ---
""" derivatives (velocities and forces) """
@inline function derivpx_gpu(u, current_dmo, ctx)
    T = eltype(u)
    du = MVector{length(u), T}(undef)

    @inbounds begin
    # dx/dt = ħω p
    for i in 1:ctx.params.nmod
        k_p = 2i-1  # index for p
        k_x = 2i    # index for x
        du[k_x] = ctx.d_wf[i, 3] * u[k_p]
    end

    # v12 and non-adiabatic phase factor phc
    dE_dia = deltaE_dia_gpu(u, ctx)
    if ctx.params.cmode
        v12 = ctx.d_lambda[1, 1] * u[2]  # λ Q_c
        phc = (v12 * ctx.d_lambda[1, 1]) / sqrt(dE_dia^2 + v12^2)
    elseif ctx.params.spinbo
        v12 = ctx.d_E[4]
        phc = zero(T)
    end
    ph = dE_dia / sqrt(dE_dia^2 + v12^2)

    # dp/dt for momentum coupling mode
    if ctx.params.cmode
        k_p1 = 1
        k_x1 = 2
        if current_dmo == 1
            du[k_p1] = -ctx.d_wf[1, 3] * u[k_x1] + phc
        elseif current_dmo == 4
            du[k_p1] = -ctx.d_wf[1, 3] * u[k_x1] - phc
        else
            du[k_p1] = -ctx.d_wf[1, 3] * u[k_x1]
        end
    end

    # dp/dt = -dV/dx for tuning modes
    for i in (1 + ctx.params.nmodc):ctx.params.nmod
        kappa_dh  = (ctx.d_kappa[i, 3] - ctx.d_kappa[i, 2])/2
        kappa_ave = (ctx.d_kappa[i, 3] + ctx.d_kappa[i, 2])/2
        k_p = 2i-1  # index for p
        k_x = 2i    # index for x
        omega = ctx.d_wf[i, 3]  # ħ=1
        # momenta tuning modes
        if current_dmo == 1
            du[k_p] = -(omega * u[k_x] + kappa_ave - ph * kappa_dh)
        elseif current_dmo == 4
            du[k_p] = -(omega * u[k_x] + kappa_ave + ph * kappa_dh)
        else
            du[k_p] = -(omega * u[k_x] + kappa_ave)
        end
    end

    end  # @inbounds
    return du
end

