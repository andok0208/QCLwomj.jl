# --- symplct4_gpu.jl ---
""" 4th order symplectic propagator """
const cr2 = 2^(1/3)
const s3 = 1 / (2 - cr2)
const symplct4_k = (s3/2, (1-s3)/2, (1-s3)/2, s3/2)
const symplct4_u = (0.0, s3, 1-2*s3, s3)

@inline function symplct4_step_gpu!(u, dt, current_dmo, ctx)
    T = eltype(u)

    @inbounds begin
    for r in 1:4
        du = derivpx_gpu(u, current_dmo, ctx)
        for i in 1:ctx.params.nmod
            k_p = 2i - 1  # index for p
            k_x = 2i      # index for x
            u[k_p] += symplct4_u[r] * du[k_p] * dt
            u[k_x] += symplct4_k[r] * du[k_x] * dt
        end
    end
    end  # @inbounds
    return nothing
end

