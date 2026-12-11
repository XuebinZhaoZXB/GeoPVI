# Private binary bridge for an isolated, persistent Julia process.
const channel = stdout
redirect_stdout(stderr) do
    include(joinpath(@__DIR__, "Bridge.jl"))
end

readsize(io) = Int(ltoh(read(io, UInt64)))
writesize(io, n) = write(io, htol(UInt64(n)))

function readvalue(io)
    tag = Char(read(io, UInt8))
    tag == 'n' && return nothing
    tag == 'b' && return read(io, UInt8) != 0
    tag == 'i' && return ltoh(read(io, Int64))
    tag == 'f' && return reinterpret(Float64, ltoh(read(io, UInt64)))
    if tag == 's'
        n = readsize(io)
        value = read(io, n)
        length(value) == n || throw(EOFError())
        return String(value)
    elseif tag == 't'
        return [readvalue(io) for _ in 1:readsize(io)]
    elseif tag == 'I' || tag == 'F'
        rank = readsize(io)
        0 <= rank <= 8 || error("invalid array rank")
        dims = Tuple(readsize(io) for _ in 1:rank)
        storage = Vector{UInt64}(undef, prod(dims))
        read!(io, storage)
        storage .= ltoh.(storage)
        values = reinterpret(tag == 'I' ? Int64 : Float64, storage)
        return copy(reshape(values, dims))
    end
    error("invalid bridge tag")
end

function writevalue(io, value)
    if value === nothing
        write(io, UInt8('n'))
    elseif value isa Bool
        write(io, UInt8('b'), UInt8(value))
    elseif value isa Integer
        write(io, UInt8('i'), htol(Int64(value)))
    elseif value isa AbstractFloat
        write(io, UInt8('f'), htol(reinterpret(UInt64, Float64(value))))
    elseif value isa AbstractString
        write(io, UInt8('s')); writesize(io, sizeof(value)); write(io, value)
    elseif value isa AbstractArray && eltype(value) <: Number
        integer = eltype(value) <: Integer
        write(io, UInt8(integer ? 'I' : 'F')); writesize(io, ndims(value))
        for n in size(value)
            writesize(io, n)
        end
        values = integer ? Int64.(vec(value)) : Float64.(vec(value))
        write(io, htol.(reinterpret(UInt64, values)))
    elseif value isa Tuple || value isa AbstractVector
        write(io, UInt8('t')); writesize(io, length(value))
        for item in value
            writevalue(io, item)
        end
    else
        error("unsupported response type: $(typeof(value))")
    end
end

writevalue(channel, ("ready", 1)); flush(channel)
while !eof(stdin)
    request = readvalue(stdin)
    name, args = request
    try
        name in ("predict", "loss_gradient", "ray") || error("unknown bridge operation")
        result = redirect_stdout(stderr) do
            getproperty(GeoPVITomo3D, Symbol(name))(args...)
        end
        writevalue(channel, ("ok", result))
    catch err
        writevalue(channel, ("error", sprint(showerror, err)))
    end
    flush(channel)
end
