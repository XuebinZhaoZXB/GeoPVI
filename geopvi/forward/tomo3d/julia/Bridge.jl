module GeoPVITomo3D
using EikonalSolvers
const EXPECTED = realpath(joinpath(@__DIR__,"vendor","EikonalSolvers","src","EikonalSolvers.jl"))
realpath(pathof(EikonalSolvers)) == EXPECTED || error("Activate the tomo3d Julia project before loading JuliaCall")

function inputs(v::AbstractArray, sources::AbstractArray, receivers::AbstractArray,
                offsets::AbstractArray, h, origin::AbstractArray, refine, factor=5, radius=3)
    vel = Array{Float64,3}(v)
    src = Array{Float64,2}(sources)
    rec = Array{Float64,2}(receivers)
    off = Vector{Int}(offsets)
    recs = [rec[off[s]+1:off[s+1],:] for s in 1:size(src,1)]
    grid = Grid3DCart(hgrid=Float64(h),cooinit=Tuple(Vector{Float64}(origin)),grsize=size(vel))
    opt = ExtraParams(refinearoundsrc=Bool(refine),radiussmoothgradsrc=0,
                      smoothgradkern=0,parallelkind=:serial,
                      grdrefpars=GridRefinementPars(downscalefactor=Int(factor),noderadius=Int(radius)))
    return vel,src,recs,grid,opt,off
end

function predict(v,s,r,off,h,o,refine,factor,radius,fields)
    vel,src,recs,grid,opt,_ = inputs(v,s,r,off,h,o,refine,factor,radius)
    if fields
        picks,tt = eiktraveltime(vel,grid,src,recs;returntt=true,extraparams=opt)
        return vcat(picks...),tt
    end
    return vcat(eiktraveltime(vel,grid,src,recs;extraparams=opt)...),nothing
end

function loss_gradient(v,s,r,offsets,h,o,refine,factor,radius,obs::AbstractArray,std::AbstractArray,fields,gradient="both")
    mode = String(gradient)
    mode in ("velocity", "source", "both") || throw(ArgumentError("invalid gradient mode: $mode"))
    vel,src,recs,grid,opt,off = inputs(v,s,r,offsets,h,o,refine,factor,radius)
    d = Vector{Float64}(obs); sigma = Vector{Float64}(std)
    picks = [d[off[i]+1:off[i+1]] for i in 1:size(src,1)]
    sigmas = [sigma[off[i]+1:off[i+1]] for i in 1:size(src,1)]
    # Upstream selects the derivative branches, not just the public return values.
    if mode == "velocity"
        gv,L,times,tt = eikgradient(vel,grid,src,recs,picks,sigmas,:gradvel;
                                  extraparams=opt,returnpicks=true,returntt=Bool(fields))
        gs = nothing
    elseif mode == "source"
        gs,L,times,tt = eikgradient(vel,grid,src,recs,picks,sigmas,:gradsrcloc;
                                  extraparams=opt,returnpicks=true,returntt=Bool(fields))
        gv = nothing
    else
        gv,gs,L,times,tt = eikgradient(vel,grid,src,recs,picks,sigmas,:gradvelandsrcloc;
                                     extraparams=opt,returnpicks=true,returntt=Bool(fields))
    end
    return L,gv,gs,vcat(times...),tt
end

function ray(field::AbstractArray,source::AbstractArray,receiver::AbstractArray,h,origin::AbstractArray,step,maxsteps)
    tt = Array{Float64,3}(field)
    grid = Grid3DCart(hgrid=Float64(h),cooinit=Tuple(Vector{Float64}(origin)),grsize=size(tt))
    try
        rays = EikonalSolvers.tracerays_singlesrc(grid,tt,Vector{Float64}(source),
                   reshape(Vector{Float64}(receiver),1,3);steplen=Float64(step),maxsteps=Int(maxsteps))
        return rays[1],"ok"
    catch err
        err isa InterruptException && rethrow()
        return zeros(0,3),sprint(showerror,err)
    end
end
end
