#include "mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>

namespace mesh {

namespace {

struct Face {
	std::array<int, 5> indices;
	math::Vec3 normal;
};

std::vector<math::Vec3> generateDodecahedronPositions(float radius) {
	const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
	const float inv_phi = 1.0f / phi;

	std::vector<math::Vec3> positions;
	positions.reserve(20);

	for (float x : { -1.0f, 1.0f }) {
		for (float y : { -1.0f, 1.0f }) {
			for (float z : { -1.0f, 1.0f }) {
				positions.emplace_back(x, y, z);
			}
		}
	}
	for (float y : { -inv_phi, inv_phi }) {
		for (float z : { -phi, phi }) {
			positions.emplace_back(0.0f, y, z);
		}
	}
	for (float x : { -inv_phi, inv_phi }) {
		for (float y : { -phi, phi }) {
			positions.emplace_back(x, y, 0.0f);
		}
	}
	for (float x : { -phi, phi }) {
		for (float z : { -inv_phi, inv_phi }) {
			positions.emplace_back(x, 0.0f, z);
		}
	}

	float max_length = 0.0f;
	for (const auto& position : positions) {
		max_length = std::max(max_length, math::length(position));
	}
	const float normalization = radius / max_length;
	for (auto& position : positions) {
		position = position * normalization;
	}

	return positions;
}

std::vector<Face> findPentagonalFaces(const std::vector<math::Vec3>& positions) {
	std::vector<Face> faces;
	std::set<std::array<int, 5>> unique_faces;

	constexpr float plane_epsilon = 1e-3f;
	const int vertex_count = int(positions.size());

	for (int i = 0; i < vertex_count; ++i) {
		for (int j = i + 1; j < vertex_count; ++j) {
			for (int k = j + 1; k < vertex_count; ++k) {
				const math::Vec3 a = positions[i];
				const math::Vec3 b = positions[j];
				const math::Vec3 c = positions[k];

				math::Vec3 normal = math::cross(b - a, c - a);
				const float normal_length = math::length(normal);
				if (normal_length < 1e-6f) {
					continue;
				}
				normal = normal * (1.0f / normal_length);

				const float plane_distance = math::dot(normal, a);

				bool all_below_or_on_plane = true;
				bool all_above_or_on_plane = true;
				std::array<int, 5> face_indices{};
				int face_vertex_count = 0;

				for (int v = 0; v < vertex_count; ++v) {
					const float distance = math::dot(normal, positions[v]) - plane_distance;
					if (distance > plane_epsilon) {
						all_below_or_on_plane = false;
					}
					if (distance < -plane_epsilon) {
						all_above_or_on_plane = false;
					}
					if (std::fabs(distance) <= plane_epsilon) {
						if (face_vertex_count < 5) {
							face_indices[face_vertex_count] = v;
						}
						++face_vertex_count;
					}
				}

				if (face_vertex_count != 5) {
					continue;
				}
				if (!all_below_or_on_plane && !all_above_or_on_plane) {
					continue;
				}
				if (!all_below_or_on_plane) {
					normal = normal * -1.0f;
				}

				std::array<int, 5> sorted_indices = face_indices;
				std::sort(sorted_indices.begin(), sorted_indices.end());
				if (!unique_faces.insert(sorted_indices).second) {
					continue;
				}

				math::Vec3 center;
				for (int index : face_indices) {
					center = center + positions[index];
				}
				center = center * (1.0f / 5.0f);

				const math::Vec3 to_first = math::normalize(positions[face_indices[0]] - center);
				const math::Vec3 bitangent = math::normalize(math::cross(normal, to_first));

				std::sort(face_indices.begin(), face_indices.end(),
					[&](int lhs, int rhs) {
						const math::Vec3 left = positions[lhs] - center;
						const math::Vec3 right = positions[rhs] - center;
						const float left_angle = std::atan2(math::dot(left, bitangent),
						                                     math::dot(left, to_first));
						const float right_angle = std::atan2(math::dot(right, bitangent),
						                                      math::dot(right, to_first));
						return left_angle < right_angle;
					});

				faces.push_back({ face_indices, normal });
			}
		}
	}

	return faces;
}

} // namespace

MeshData createDodecahedron(float radius) {
	const std::vector<math::Vec3> positions = generateDodecahedronPositions(radius);
	const std::vector<Face> faces = findPentagonalFaces(positions);

	MeshData result;
	result.vertices.reserve(faces.size() * 5);
	result.indices.reserve(faces.size() * 9);

	for (const auto& face : faces) {
		math::Vec3 center;
		for (int index : face.indices) {
			center = center + positions[index];
		}
		center = center * (1.0f / 5.0f);

		// Generate a tangent frame in the plane of the pentagon. Its radius is
		// used to normalize the coordinates into [0, 1] for every face.
		const math::Vec3 to_first = math::normalize(positions[face.indices[0]] - center);
		const math::Vec3 bitangent = math::normalize(math::cross(face.normal, to_first));
		const float face_radius =
			std::max(math::length(positions[face.indices[0]] - center), 1e-5f);

		const uint32_t base_index = uint32_t(result.vertices.size());

		for (int index : face.indices) {
			const math::Vec3& position = positions[index];
			const math::Vec3 local = position - center;

			result.vertices.push_back({
				.position = position,
				.normal = face.normal,
				.tex_coord = {
					0.5f + 0.5f * math::dot(local, to_first) / face_radius,
					0.5f + 0.5f * math::dot(local, bitangent) / face_radius,
				},
			});
		}

		// A pentagon is split into a triangle fan: (0, 1, 2), (0, 2, 3), (0, 3, 4).
		result.indices.push_back(base_index + 0);
		result.indices.push_back(base_index + 1);
		result.indices.push_back(base_index + 2);
		result.indices.push_back(base_index + 0);
		result.indices.push_back(base_index + 2);
		result.indices.push_back(base_index + 3);
		result.indices.push_back(base_index + 0);
		result.indices.push_back(base_index + 3);
		result.indices.push_back(base_index + 4);
	}

	return result;
}

MeshData createPlane(float width, float depth) {
	MeshData result;

	const float half_width = width * 0.5f;
	const float half_depth = depth * 0.5f;

	result.vertices = {
		{ .position = { -half_width, 0.0f, -half_depth }, .normal = { 0.0f, 1.0f, 0.0f }, .tex_coord = { 0.0f, 0.0f } },
		{ .position = {  half_width, 0.0f, -half_depth }, .normal = { 0.0f, 1.0f, 0.0f }, .tex_coord = { 1.0f, 0.0f } },
		{ .position = {  half_width, 0.0f,  half_depth }, .normal = { 0.0f, 1.0f, 0.0f }, .tex_coord = { 1.0f, 1.0f } },
		{ .position = { -half_width, 0.0f,  half_depth }, .normal = { 0.0f, 1.0f, 0.0f }, .tex_coord = { 0.0f, 1.0f } },
	};

	result.indices = { 0, 1, 2, 0, 2, 3 };

	return result;
}

} // namespace mesh
