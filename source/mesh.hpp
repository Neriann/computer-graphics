#pragma once

#include <cstdint>
#include <vector>

#include "math.hpp"

namespace mesh {

struct Vertex {
	math::Vec3 position;
	math::Vec3 normal;
	math::Vec2 tex_coord;
};

static_assert(sizeof(Vertex) == 8 * sizeof(float), "Vertex must be tightly packed");

struct MeshData {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

// Builds a regular dodecahedron (variant 10) centered at the origin.
// Every pentagonal face is split into three triangles. Vertices are duplicated
// per face so that flat normals are produced, while texture coordinates are
// generated procedurally in the plane of each face.
MeshData createDodecahedron(float radius = 1.0f);

// Builds a unit plane in the XZ plane with its normal pointing up (+Y) and
// texture coordinates in the [0, 1] range.
MeshData createPlane(float width = 1.0f, float depth = 1.0f);

} // namespace mesh
