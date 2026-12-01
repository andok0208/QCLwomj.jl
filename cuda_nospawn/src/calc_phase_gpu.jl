# --- calc_phase_gpu.jl ---
""" calculate phase factor """
@inline function calc_phase_gpu(u, dt, dmo, ctx)
    T = eltype(u)

    dE21dt = deltaE_ad_gpu(u, ctx) * dt

    if dmo == 1 || dmo == 4  # (rho11, rho22)
        return one(Complex{T})
    elseif dmo == 2          # rho12
        #return exp( im*dE21dt)
        return cis(dE21dt)
    elseif dmo == 3          # rho21
        #return exp(-im*dE21dt)
        return cis(-dE21dt)
    else
        return one(Complex{T})
    end
end

