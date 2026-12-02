#include "application.hpp"

#include "math.hpp"
#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>
#include <stb_image.h>

namespace application {

namespace {

constexpr int max_objects = 5;
constexpr uint32_t max_point_lights = 32;
constexpr uint32_t max_spot_lights = 16;
constexpr uint32_t max_debug_triangle_vertices = 4096;
constexpr uint32_t max_debug_line_vertices = 8192;

constexpr int mesh_dodecahedron = 0;
constexpr int mesh_plane = 1;
constexpr int mesh_count = 2;

// bit 0 of the push constant flags: animated multi-sampling of the albedo.
constexpr uint32_t push_flag_animated_sampling = 1u;

struct SceneUniform {
	alignas(16) math::Mat4 view_projection;
	alignas(16) float camera_position[4];
	alignas(16) float ambient_color[4];
	alignas(16) float directional_direction[4];
	alignas(16) float directional_color[4];
	alignas(16) float light_counts[4];
	alignas(16) math::Mat4 sun_view_projection;
	alignas(16) math::Mat4 spot_view_projection;
	alignas(16) float shadow_options[4]; // sun enabled, packed spot index or -1
};

static_assert(sizeof(SceneUniform) == 288, "Scene UBO layout must match std140");

// Element of a dynamic uniform buffer. The current element is selected with a
// dynamic offset in vkCmdBindDescriptorSets.
struct ModelUniform {
	alignas(16) math::Mat4 model;
	alignas(16) float tint[4];
	alignas(16) float specular_color[4]; // rgb - color, w - strength
	alignas(16) float material[4];       // x - shininess, y - emissive, z - UV scale
};

static_assert(sizeof(ModelUniform) == 112, "Model UBO layout must match std140");

struct ObjectPushConstants {
	uint32_t flags;
	float time;
	float emissive_scale;
	float padding;
};

static_assert(sizeof(ObjectPushConstants) == 16,
              "Push constant block must be 16 bytes");

struct PointLightGpu {
	alignas(16) float position[4];
	alignas(16) float color_intensity[4];
};

static_assert(sizeof(PointLightGpu) == 32, "Point light layout must match std430");

struct SpotLightGpu {
	alignas(16) float position_intensity[4];
	alignas(16) float direction_inner_cos[4];
	alignas(16) float color_outer_cos[4];
};

static_assert(sizeof(SpotLightGpu) == 48, "Spot light layout must match std430");

struct DebugVertex {
	math::Vec3 position;
	math::Vec3 color;
};

static_assert(sizeof(DebugVertex) == 6 * sizeof(float),
              "Debug vertex must be tightly packed");

struct ObjectSettings {
	bool visible = true;
	int mesh_index = mesh_dodecahedron;
	int material_index = 0;
	math::Vec3 position{};
	math::Vec3 rotation{};
	math::Vec3 scale{ 1.0f, 1.0f, 1.0f };
	math::Vec3 tint{ 1.0f, 1.0f, 1.0f };
	math::Vec3 specular_color{ 1.0f, 1.0f, 1.0f };
	float shininess = 64.0f;
	float specular_strength = 0.6f;
	float emissive_strength = 1.0f;
	float uv_scale = 1.0f;
	bool nontrivial_sampling = false;
};

struct AnimationSettings {
	bool playing = true;
	float speed = 0.8f;
	float radius = 1.6f;
	float vertical_amplitude = 0.45f;
	float spin_speed = 35.0f;
	float phase = 0.0f;
	float time = 0.0f;

	math::Vec3 trajectoryOffset() const {
		return {
			radius * std::sin(time),
			vertical_amplitude * std::sin(2.0f * time + phase),
			radius * std::cos(time),
		};
	}

	math::Vec3 spinOffset() const {
		return {
			spin_speed * time * 0.65f,
			spin_speed * time,
			spin_speed * time * 0.25f,
		};
	}
};

struct CameraSettings {
	math::Vec3 position{ 0.0f, 1.7f, 10.5f };
	float yaw = 0.0f;
	float pitch = -0.1f;
	float fov_degrees = 45.0f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;
	bool perspective = true;
	float ortho_scale = 4.0f;
};

struct PointLightSettings {
	bool enabled = true;
	math::Vec3 position{};
	math::Vec3 color{ 1.0f, 1.0f, 1.0f };
	float intensity = 10.0f;
};

struct SpotLightSettings {
	bool enabled = true;
	math::Vec3 position{};
	math::Vec3 direction{ 0.0f, -1.0f, 0.0f };
	math::Vec3 color{ 1.0f, 1.0f, 1.0f };
	float intensity = 20.0f;
	float inner_angle_degrees = 14.0f;
	float outer_angle_degrees = 26.0f;
};

struct LightingSettings {
	math::Vec3 ambient_color{ 1.0f, 1.0f, 1.0f };
	float ambient_intensity = 0.08f;
	math::Vec3 directional_direction{ 0.35f, 0.85f, 0.4f };
	math::Vec3 directional_color{ 1.0f, 0.96f, 0.88f };
	float directional_intensity = 0.9f;
	bool show_light_sources = false;
	std::vector<PointLightSettings> point_lights;
	std::vector<SpotLightSettings> spot_lights;
};

struct ShadowSettings {
	bool sun_enabled = true;
	bool spot_enabled = true;
	float sun_width = 18.0f;
	float constant_bias = 2.0f;
	float slope_bias = 2.0f;
};

struct ShadowMap {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	bool initialized = false;
};

constexpr VkExtent2D shadow_extent{ 2048, 2048 };
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
ShadowSettings shadows;
ShadowMap sun_map;
ShadowMap spot_map;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t width = 0;
	uint32_t height = 0;
	bool srgb = false;
	std::string path;
};

struct Material {
	std::string name;
	int albedo_texture = 0;
	int specular_texture = 0;
	int emissive_texture = 0;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct GpuMesh {
	VkBuffer vertex_buffer = VK_NULL_HANDLE;
	VmaAllocation vertex_allocation = VK_NULL_HANDLE;
	VkBuffer index_buffer = VK_NULL_HANDLE;
	VmaAllocation index_allocation = VK_NULL_HANDLE;
	uint32_t index_count = 0;
};

struct MaterialDefinition {
	const char* name;
	const char* albedo;
	const char* specular;
	const char* emissive;
};

// A missing specular or emissive texture is replaced by a one-pixel black
// texture, so the corresponding contribution becomes exactly zero.
constexpr MaterialDefinition material_definitions[] = {
	{
		"Neon Grid",
		"assets/textures/albedo_grid.png",
		"assets/textures/specular_grid.png",
		"assets/textures/emissive_noise.png",
	},
	{
		"Bricks",
		"assets/textures/albedo_bricks.png",
		"assets/textures/specular_bricks.png",
		nullptr,
	},
	{
		"Wood",
		"assets/textures/albedo_wood.png",
		"assets/textures/specular_wood.png",
		nullptr,
	},
	{
		"Marble",
		"assets/textures/albedo_marble.png",
		"assets/textures/specular_marble.png",
		nullptr,
	},
	{
		"Metal Panels",
		"assets/textures/albedo_metal.png",
		"assets/textures/specular_metal.png",
		"assets/textures/emissive_circuit.png",
	},
	{
		"Stone Floor",
		"assets/textures/albedo_floor.png",
		"assets/textures/specular_floor.png",
		nullptr,
	},
};

constexpr int material_count =
	int(sizeof(material_definitions) / sizeof(material_definitions[0]));

VkShaderModule vertex_shader_module = VK_NULL_HANDLE;
VkShaderModule fragment_shader_module = VK_NULL_HANDLE;
VkShaderModule debug_vertex_shader_module = VK_NULL_HANDLE;
VkShaderModule debug_fragment_shader_module = VK_NULL_HANDLE;

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkPipelineLayout debug_pipeline_layout = VK_NULL_HANDLE;
VkPipeline debug_triangle_pipeline = VK_NULL_HANDLE;
VkPipeline debug_line_pipeline = VK_NULL_HANDLE;

VkCommandPool upload_command_pool = VK_NULL_HANDLE;

VkSampler texture_sampler = VK_NULL_HANDLE;

VkBuffer model_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation model_uniform_allocation = VK_NULL_HANDLE;
uint8_t* model_uniform_mapped = nullptr;
VkDeviceSize model_uniform_stride = 0;

VkBuffer scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation scene_uniform_allocation = VK_NULL_HANDLE;
SceneUniform* scene_uniform_mapped = nullptr;

VkBuffer point_light_buffer = VK_NULL_HANDLE;
VmaAllocation point_light_allocation = VK_NULL_HANDLE;
PointLightGpu* point_light_mapped = nullptr;

VkBuffer spot_light_buffer = VK_NULL_HANDLE;
VmaAllocation spot_light_allocation = VK_NULL_HANDLE;
SpotLightGpu* spot_light_mapped = nullptr;

VkBuffer debug_triangle_buffer = VK_NULL_HANDLE;
VmaAllocation debug_triangle_allocation = VK_NULL_HANDLE;
DebugVertex* debug_triangle_mapped = nullptr;
uint32_t debug_triangle_vertex_count = 0;

VkBuffer debug_line_buffer = VK_NULL_HANDLE;
VmaAllocation debug_line_allocation = VK_NULL_HANDLE;
DebugVertex* debug_line_mapped = nullptr;
uint32_t debug_line_vertex_count = 0;

GpuMesh gpu_meshes[mesh_count];
std::vector<Texture> textures;
std::vector<Material> materials;

ObjectSettings objects[max_objects];
AnimationSettings animation;
CameraSettings camera;
LightingSettings lighting;

float sampling_time = 0.0f;

std::vector<char> readFile(const std::string& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file.is_open()) {
		return {};
	}

	const std::streamsize size = file.tellg();
	if (size <= 0) {
		return {};
	}

	std::vector<char> buffer(static_cast<size_t>(size));
	file.seekg(0, std::ios::beg);
	file.read(buffer.data(), size);
	return buffer;
}

VkShaderModule createShaderModule(const char* name) {
	const std::string candidates[] = {
		std::string("shaders/") + name,
		std::string("../shaders/") + name,
		std::string("../../shaders/") + name,
	};

	std::vector<char> code;
	for (const auto& candidate : candidates) {
		code = readFile(candidate);
		if (!code.empty()) {
			break;
		}
	}

	if (code.empty() || code.size() % sizeof(uint32_t) != 0) {
		std::cerr << "Failed to load shader " << name << '\n';
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &create_info,
	                         nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module " << name << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation, void** mapped) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	};

	VmaAllocationInfo info{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
	                    &allocation_info, &buffer, &allocation, &info) != VK_SUCCESS) {
		return false;
	}
	if (mapped != nullptr) {
		*mapped = info.pMappedData;
	}
	return true;
}

bool createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                             VkBuffer& buffer, VmaAllocation& allocation) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};

	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
	                    &allocation_info, &buffer, &allocation, nullptr) != VK_SUCCESS) {
		return false;
	}
	return true;
}

VkCommandBuffer beginUploadCommands() {
	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload_command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(graphics::internal::context.device, &allocate_info,
	                             &command_buffer) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(command_buffer, &begin_info);
	return command_buffer;
}

void endUploadCommands(VkCommandBuffer command_buffer) {
	vkEndCommandBuffer(command_buffer);

	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};

	vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submit_info,
	              VK_NULL_HANDLE);
	vkQueueWaitIdle(graphics::internal::context.graphics_queue);
	vkFreeCommandBuffers(graphics::internal::context.device, upload_command_pool,
	                     1, &command_buffer);
}

bool uploadBuffer(VkBuffer destination, const void* data, VkDeviceSize size) {
	VkBuffer staging_buffer = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	void* staging_mapped = nullptr;

	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  staging_buffer, staging_allocation, &staging_mapped)) {
		return false;
	}

	std::memcpy(staging_mapped, data, size_t(size));

	VkCommandBuffer command_buffer = beginUploadCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
		                 staging_allocation);
		return false;
	}

	const VkBufferCopy copy_region = {
		.srcOffset = 0,
		.dstOffset = 0,
		.size = size,
	};
	vkCmdCopyBuffer(command_buffer, staging_buffer, destination, 1, &copy_region);

	endUploadCommands(command_buffer);

	vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
	                 staging_allocation);
	return true;
}

bool createGpuMesh(const mesh::MeshData& data, GpuMesh& gpu_mesh) {
	const VkDeviceSize vertex_size =
		VkDeviceSize(data.vertices.size()) * sizeof(mesh::Vertex);
	const VkDeviceSize index_size =
		VkDeviceSize(data.indices.size()) * sizeof(uint32_t);

	if (!createDeviceLocalBuffer(vertex_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                             gpu_mesh.vertex_buffer, gpu_mesh.vertex_allocation)) {
		std::cerr << "Failed to create device-local vertex buffer\n";
		return false;
	}
	if (!uploadBuffer(gpu_mesh.vertex_buffer, data.vertices.data(), vertex_size)) {
		std::cerr << "Failed to upload vertex buffer\n";
		return false;
	}

	if (!createDeviceLocalBuffer(index_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                             gpu_mesh.index_buffer, gpu_mesh.index_allocation)) {
		std::cerr << "Failed to create device-local index buffer\n";
		return false;
	}
	if (!uploadBuffer(gpu_mesh.index_buffer, data.indices.data(), index_size)) {
		std::cerr << "Failed to upload index buffer\n";
		return false;
	}

	gpu_mesh.index_count = uint32_t(data.indices.size());
	return true;
}

void transitionImageLayout(VkCommandBuffer command_buffer, VkImage image,
                           VkImageLayout old_layout, VkImageLayout new_layout,
                           uint32_t base_mip_level, uint32_t mip_count) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = base_mip_level,
			.levelCount = mip_count,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	VkPipelineStageFlags source_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkPipelineStageFlags destination_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkAccessFlags source_access = 0;
	VkAccessFlags destination_access = 0;

	if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED &&
	    new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		source_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		destination_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		destination_access = VK_ACCESS_TRANSFER_WRITE_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
	           new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
		source_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		destination_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		source_access = VK_ACCESS_TRANSFER_WRITE_BIT;
		destination_access = VK_ACCESS_TRANSFER_READ_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
	           new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		source_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		destination_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		source_access = VK_ACCESS_TRANSFER_WRITE_BIT;
		destination_access = VK_ACCESS_SHADER_READ_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
	           new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		source_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		destination_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		source_access = VK_ACCESS_TRANSFER_READ_BIT;
		destination_access = VK_ACCESS_SHADER_READ_BIT;
	}

	VkImageMemoryBarrier mutable_barrier = barrier;
	mutable_barrier.srcAccessMask = source_access;
	mutable_barrier.dstAccessMask = destination_access;

	vkCmdPipelineBarrier(command_buffer, source_stage, destination_stage, 0,
	                     0, nullptr, 0, nullptr, 1, &mutable_barrier);
}

bool createTextureFromPixels(const uint8_t* pixels, uint32_t width, uint32_t height,
                             bool srgb, const std::string& name, Texture& texture) {
	const VkFormat format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
	const uint32_t mip_levels =
		uint32_t(std::floor(std::log2(float(std::max(width, height))))) + 1;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = { width, height, 1 },
		.mipLevels = mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
		         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		         VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	if (vmaCreateImage(graphics::internal::context.allocator, &image_info,
	                   &allocation_info, &image, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create image for texture " << name << '\n';
		return false;
	}

	const VkDeviceSize image_size = VkDeviceSize(width) * height * 4;
	VkBuffer staging_buffer = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	void* staging_mapped = nullptr;
	if (!createBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  staging_buffer, staging_allocation, &staging_mapped)) {
		std::cerr << "Failed to create staging buffer for texture " << name << '\n';
		vmaDestroyImage(graphics::internal::context.allocator, image, allocation);
		return false;
	}
	std::memcpy(staging_mapped, pixels, size_t(image_size));

	VkCommandBuffer command_buffer = beginUploadCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
		                 staging_allocation);
		vmaDestroyImage(graphics::internal::context.allocator, image, allocation);
		return false;
	}

	transitionImageLayout(command_buffer, image, VK_IMAGE_LAYOUT_UNDEFINED,
	                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, mip_levels);

	const VkBufferImageCopy copy_region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = { 0, 0, 0 },
		.imageExtent = { width, height, 1 },
	};
	vkCmdCopyBufferToImage(command_buffer, staging_buffer, image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

	if (mip_levels > 1) {
		transitionImageLayout(command_buffer, image,
		                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);

		for (uint32_t level = 1; level < mip_levels; ++level) {
			VkImageBlit blit = {};
			blit.srcSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = level - 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			blit.srcOffsets[0] = { 0, 0, 0 };
			blit.srcOffsets[1] = {
				int32_t(std::max(1u, width >> (level - 1))),
				int32_t(std::max(1u, height >> (level - 1))),
				1,
			};
			blit.dstSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = level,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			blit.dstOffsets[0] = { 0, 0, 0 };
			blit.dstOffsets[1] = {
				int32_t(std::max(1u, width >> level)),
				int32_t(std::max(1u, height >> level)),
				1,
			};

			vkCmdBlitImage(command_buffer, image,
			               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			               image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			               1, &blit, VK_FILTER_LINEAR);

			transitionImageLayout(command_buffer, image,
			                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			                      level, 1);
		}

		transitionImageLayout(command_buffer, image,
		                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                      0, mip_levels);
	} else {
		transitionImageLayout(command_buffer, image,
		                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
	}

	endUploadCommands(command_buffer);

	vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
	                 staging_allocation);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = mip_levels,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	VkImageView view = VK_NULL_HANDLE;
	if (vkCreateImageView(graphics::internal::context.device, &view_info,
	                      nullptr, &view) != VK_SUCCESS) {
		std::cerr << "Failed to create image view for texture " << name << '\n';
		vmaDestroyImage(graphics::internal::context.allocator, image, allocation);
		return false;
	}

	texture.image = image;
	texture.allocation = allocation;
	texture.view = view;
	texture.width = width;
	texture.height = height;
	texture.srgb = srgb;
	texture.path = name;
	return true;
}

bool createSolidTexture(uint8_t red, uint8_t green, uint8_t blue, uint8_t alpha,
                        const std::string& name, Texture& texture) {
	const uint8_t pixel[4] = { red, green, blue, alpha };
	return createTextureFromPixels(pixel, 1, 1, false, name, texture);
}

bool loadTextureFile(const std::string& path, bool srgb, Texture& texture) {
	const std::string candidates[] = {
		path,
		std::string("../") + path,
		std::string("../../") + path,
	};

	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = nullptr;

	for (const auto& candidate : candidates) {
		pixels = stbi_load(candidate.c_str(), &width, &height, &channels, STBI_rgb_alpha);
		if (pixels != nullptr) {
			break;
		}
	}

	if (pixels == nullptr) {
		std::cerr << "Failed to load texture " << path << '\n';
		return false;
	}

	const bool result = createTextureFromPixels(pixels, uint32_t(width), uint32_t(height),
	                                            srgb, path, texture);
	stbi_image_free(pixels);
	return result;
}

int findOrLoadTexture(const std::string& path, bool srgb) {
	if (path.empty()) {
		return 0;
	}
	for (size_t i = 0; i < textures.size(); ++i) {
		if (textures[i].path == path && textures[i].srgb == srgb) {
			return int(i);
		}
	}

	Texture texture;
	if (!loadTextureFile(path, srgb, texture)) {
		return 0;
	}
	textures.push_back(std::move(texture));
	return int(textures.size()) - 1;
}

bool createTextureSampler() {
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.compareOp = VK_COMPARE_OP_NEVER,
		.minLod = 0.0f,
		.maxLod = VK_LOD_CLAMP_NONE,
	};

	if (vkCreateSampler(graphics::internal::context.device, &sampler_info,
	                    nullptr, &texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler\n";
		return false;
	}
	return true;
}

bool buildMaterials() {
	Texture black;
	if (!createSolidTexture(0, 0, 0, 255, "<black 1x1>", black)) {
		std::cerr << "Failed to create black fallback texture\n";
		return false;
	}
	textures.push_back(std::move(black));

	for (const MaterialDefinition& definition : material_definitions) {
		Material material;
		material.name = definition.name;
		material.albedo_texture = findOrLoadTexture(definition.albedo, true);
		material.specular_texture = findOrLoadTexture(
			definition.specular == nullptr ? "" : definition.specular, false);
		material.emissive_texture = findOrLoadTexture(
			definition.emissive == nullptr ? "" : definition.emissive, true);
		materials.push_back(std::move(material));
	}
	return true;
}

math::Vec3 safeDirection(const math::Vec3& direction, const math::Vec3& fallback) {
	if (math::length(direction) < 1e-5f) {
		return fallback;
	}
	return math::normalize(direction);
}

math::Vec3 lightMarkerColor(const math::Vec3& color) {
	return {
		math::clamp(color.x * 1.4f, 0.0f, 1.0f),
		math::clamp(color.y * 1.4f, 0.0f, 1.0f),
		math::clamp(color.z * 1.4f, 0.0f, 1.0f),
	};
}

void appendTriangle(std::vector<DebugVertex>& vertices,
                    const math::Vec3& a, const math::Vec3& b, const math::Vec3& c,
                    const math::Vec3& color) {
	vertices.push_back({ .position = a, .color = color });
	vertices.push_back({ .position = b, .color = color });
	vertices.push_back({ .position = c, .color = color });
}

void appendCube(std::vector<DebugVertex>& vertices, const math::Vec3& center,
                float half_size, const math::Vec3& color) {
	const math::Vec3 corners[8] = {
		center + math::Vec3{ -half_size, -half_size, -half_size },
		center + math::Vec3{  half_size, -half_size, -half_size },
		center + math::Vec3{  half_size,  half_size, -half_size },
		center + math::Vec3{ -half_size,  half_size, -half_size },
		center + math::Vec3{ -half_size, -half_size,  half_size },
		center + math::Vec3{  half_size, -half_size,  half_size },
		center + math::Vec3{  half_size,  half_size,  half_size },
		center + math::Vec3{ -half_size,  half_size,  half_size },
	};

	const int faces[6][4] = {
		{ 0, 3, 2, 1 },
		{ 4, 5, 6, 7 },
		{ 0, 1, 5, 4 },
		{ 3, 7, 6, 2 },
		{ 0, 4, 7, 3 },
		{ 1, 2, 6, 5 },
	};

	for (const auto& face : faces) {
		const math::Vec3& a = corners[face[0]];
		const math::Vec3& b = corners[face[1]];
		const math::Vec3& c = corners[face[2]];
		const math::Vec3& d = corners[face[3]];
		appendTriangle(vertices, a, b, c, color);
		appendTriangle(vertices, a, c, d, color);
	}
}

void appendDebugLine(std::vector<DebugVertex>& vertices,
                     const math::Vec3& a, const math::Vec3& b,
                     const math::Vec3& color) {
	vertices.push_back({ .position = a, .color = color });
	vertices.push_back({ .position = b, .color = color });
}

void appendSpotCone(std::vector<DebugVertex>& vertices,
                    const SpotLightSettings& light, float angle_degrees,
                    const math::Vec3& color, bool draw_spokes) {
	const math::Vec3 direction = safeDirection(light.direction, { 0.0f, -1.0f, 0.0f });
	const math::Vec3 up = std::fabs(direction.y) > 0.99f
		? math::Vec3{ 0.0f, 0.0f, 1.0f }
		: math::Vec3{ 0.0f, 1.0f, 0.0f };
	const math::Vec3 right = math::normalize(math::cross(direction, up));
	const math::Vec3 cone_up = math::normalize(math::cross(right, direction));

	const float angle = math::radians(math::clamp(angle_degrees, 1.0f, 85.0f));
	const float length = 2.4f;
	const float radius = length * std::tan(angle);
	const math::Vec3 center = light.position + direction * length;

	constexpr int segments = 24;
	math::Vec3 previous = center + right * radius;
	for (int i = 1; i <= segments; ++i) {
		const float a = 2.0f * math::pi * float(i) / float(segments);
		const math::Vec3 point = center +
			right * (std::cos(a) * radius) +
			cone_up * (std::sin(a) * radius);
		if (draw_spokes && i % 3 == 0) {
			appendDebugLine(vertices, light.position, point, color);
		}
		appendDebugLine(vertices, previous, point, color);
		previous = point;
	}
}

bool createDescriptorLayoutsAndPool() {
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 4,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = uint32_t(sizeof(scene_bindings) / sizeof(scene_bindings[0])),
		.pBindings = scene_bindings,
	};

	if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &scene_layout_info,
	                                nullptr, &scene_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	const VkDescriptorSetLayoutBinding material_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo material_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = uint32_t(sizeof(material_bindings) / sizeof(material_bindings[0])),
		.pBindings = material_bindings,
	};

	if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &material_layout_info,
	                                nullptr, &material_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create material descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = uint32_t(material_count),
		},
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = uint32_t(material_count) * 3 + 2,
		},
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = uint32_t(1 + material_count),
		.poolSizeCount = uint32_t(sizeof(pool_sizes) / sizeof(pool_sizes[0])),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(graphics::internal::context.device, &pool_info,
	                           nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}
	return true;
}

bool createBuffers() {
	if (!createBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                  scene_uniform_buffer, scene_uniform_allocation,
	                  reinterpret_cast<void**>(&scene_uniform_mapped))) {
		std::cerr << "Failed to create scene uniform buffer\n";
		return false;
	}

	if (!createBuffer(sizeof(PointLightGpu) * max_point_lights,
	                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                  point_light_buffer, point_light_allocation,
	                  reinterpret_cast<void**>(&point_light_mapped))) {
		std::cerr << "Failed to create point light storage buffer\n";
		return false;
	}

	if (!createBuffer(sizeof(SpotLightGpu) * max_spot_lights,
	                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                  spot_light_buffer, spot_light_allocation,
	                  reinterpret_cast<void**>(&spot_light_mapped))) {
		std::cerr << "Failed to create spot light storage buffer\n";
		return false;
	}

	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	const VkDeviceSize alignment =
		std::max<VkDeviceSize>(VkDeviceSize(properties.limits.minUniformBufferOffsetAlignment), 1);
	model_uniform_stride =
		(VkDeviceSize(sizeof(ModelUniform)) + alignment - 1) / alignment * alignment;

	if (!createBuffer(model_uniform_stride * max_objects,
	                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                  model_uniform_buffer, model_uniform_allocation,
	                  reinterpret_cast<void**>(&model_uniform_mapped))) {
		std::cerr << "Failed to create dynamic model uniform buffer\n";
		return false;
	}

	if (!createBuffer(sizeof(DebugVertex) * max_debug_triangle_vertices,
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                  debug_triangle_buffer, debug_triangle_allocation,
	                  reinterpret_cast<void**>(&debug_triangle_mapped))) {
		std::cerr << "Failed to create debug triangle buffer\n";
		return false;
	}

	if (!createBuffer(sizeof(DebugVertex) * max_debug_line_vertices,
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                  debug_line_buffer, debug_line_allocation,
	                  reinterpret_cast<void**>(&debug_line_mapped))) {
		std::cerr << "Failed to create debug line buffer\n";
		return false;
	}
	return true;
}

bool allocateDescriptors() {
	const VkDescriptorSetAllocateInfo scene_allocate = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &scene_set_layout,
	};

	if (vkAllocateDescriptorSets(graphics::internal::context.device, &scene_allocate,
	                             &scene_descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene descriptor set\n";
		return false;
	}

	std::vector<VkDescriptorSetLayout> material_layouts(size_t(material_count),
	                                                   material_set_layout);
	std::vector<VkDescriptorSet> material_sets(size_t(material_count), VK_NULL_HANDLE);

	const VkDescriptorSetAllocateInfo material_allocate = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = uint32_t(material_count),
		.pSetLayouts = material_layouts.data(),
	};

	if (vkAllocateDescriptorSets(graphics::internal::context.device, &material_allocate,
	                             material_sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate material descriptor sets\n";
		return false;
	}

	const VkDescriptorBufferInfo scene_buffer_info = {
		.buffer = scene_uniform_buffer,
		.offset = 0,
		.range = sizeof(SceneUniform),
	};

	const VkDescriptorBufferInfo point_buffer_info = {
		.buffer = point_light_buffer,
		.offset = 0,
		.range = VkDeviceSize(sizeof(PointLightGpu) * max_point_lights),
	};

	const VkDescriptorBufferInfo spot_buffer_info = {
		.buffer = spot_light_buffer,
		.offset = 0,
		.range = VkDeviceSize(sizeof(SpotLightGpu) * max_spot_lights),
	};

	const VkDescriptorImageInfo sun_image{
		shadow_sampler, sun_map.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
	};
	const VkDescriptorImageInfo spot_image{
		shadow_sampler, spot_map.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
	};
	const VkWriteDescriptorSet scene_writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 3,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &sun_image,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 4,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &spot_image,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &scene_buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &point_buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &spot_buffer_info,
		},
	};

	vkUpdateDescriptorSets(graphics::internal::context.device,
	                       uint32_t(sizeof(scene_writes) / sizeof(scene_writes[0])),
	                       scene_writes, 0, nullptr);

	const VkDescriptorBufferInfo model_buffer_info = {
		.buffer = model_uniform_buffer,
		.offset = 0,
		.range = sizeof(ModelUniform),
	};

	for (int i = 0; i < material_count; ++i) {
		Material& material = materials[size_t(i)];
		material.descriptor_set = material_sets[size_t(i)];

		const Texture& albedo = textures[size_t(material.albedo_texture)];
		const Texture& specular = textures[size_t(material.specular_texture)];
		const Texture& emissive = textures[size_t(material.emissive_texture)];

		const VkDescriptorImageInfo albedo_info = {
			.sampler = texture_sampler,
			.imageView = albedo.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkDescriptorImageInfo specular_info = {
			.sampler = texture_sampler,
			.imageView = specular.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkDescriptorImageInfo emissive_info = {
			.sampler = texture_sampler,
			.imageView = emissive.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};

		const VkWriteDescriptorSet writes[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = material.descriptor_set,
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &model_buffer_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = material.descriptor_set,
				.dstBinding = 1,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &albedo_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = material.descriptor_set,
				.dstBinding = 2,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &specular_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = material.descriptor_set,
				.dstBinding = 3,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &emissive_info,
			},
		};

		vkUpdateDescriptorSets(graphics::internal::context.device,
		                       uint32_t(sizeof(writes) / sizeof(writes[0])),
		                       writes, 0, nullptr);
	}
	return true;
}

bool createMeshes() {
	const mesh::MeshData dodecahedron = mesh::createDodecahedron(1.0f);
	if (!createGpuMesh(dodecahedron, gpu_meshes[mesh_dodecahedron])) {
		return false;
	}

	const mesh::MeshData plane = mesh::createPlane(1.0f, 1.0f);
	if (!createGpuMesh(plane, gpu_meshes[mesh_plane])) {
		return false;
	}
	return true;
}

bool createShadowMap(ShadowMap& map) {
	const auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = { shadow_extent.width, shadow_extent.height, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info{ .usage = VMA_MEMORY_USAGE_AUTO };
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &map.image,
	                    &map.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
	};
	return vkCreateImageView(context.device, &view_info, nullptr, &map.view) == VK_SUCCESS;
}

bool createShadowPipeline() {
	const VkDevice device = graphics::internal::context.device;
	const VkPushConstantRange light_matrix{ VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(math::Mat4) };
	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &material_set_layout,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &light_matrix,
	};
	if (vkCreatePipelineLayout(device, &layout_info, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	const VkShaderModule module = createShaderModule("shadow.vert.spv");
	if (module == VK_NULL_HANDLE) {
		return false;
	}
	const VkPipelineShaderStageCreateInfo shader{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = module,
		.pName = "main",
	};
	const VkVertexInputBindingDescription binding{ 0, sizeof(mesh::Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
	const VkVertexInputAttributeDescription position{
		0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh::Vertex, position)
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &position,
	};
	const VkPipelineInputAssemblyStateCreateInfo assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkViewport viewport{ 0.0f, 0.0f, float(shadow_extent.width), float(shadow_extent.height), 0.0f, 1.0f };
	const VkRect2D scissor{ { 0, 0 }, shadow_extent };
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &scissor,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkDynamicState bias = VK_DYNAMIC_STATE_DEPTH_BIAS;
	const VkPipelineDynamicStateCreateInfo dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 1,
		.pDynamicStates = &bias,
	};
	const VkPipelineRenderingCreateInfo rendering{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	const VkGraphicsPipelineCreateInfo pipeline{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering,
		.stageCount = 1,
		.pStages = &shader,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth,
		.pDynamicState = &dynamic,
		.layout = shadow_pipeline_layout,
	};
	const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline,
	                                                  nullptr, &shadow_pipeline);
	vkDestroyShaderModule(device, module, nullptr);
	return result == VK_SUCCESS;
}

bool createShadowResources() {
	const auto& context = graphics::internal::context;
	for (const VkFormat format : { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM }) {
		VkFormatProperties3 properties3{ .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
		VkFormatProperties2 properties2{
			.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
			.pNext = &properties3,
		};
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties2);
		constexpr VkFormatFeatureFlags2 required =
			VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
			VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
			VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
		if ((properties3.optimalTilingFeatures & required) == required) {
			shadow_format = format;
			break;
		}
	}
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No sampled depth format with comparison support\n";
		return false;
	}

	const VkSamplerCreateInfo sampler{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(context.device, &sampler, nullptr, &shadow_sampler) == VK_SUCCESS &&
	       createShadowMap(sun_map) && createShadowMap(spot_map) && createShadowPipeline();
}

void destroyShadowResources() {
	const auto& context = graphics::internal::context;
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	for (const ShadowMap* map : { &sun_map, &spot_map }) {
		vkDestroyImageView(context.device, map->view, nullptr);
		if (map->image != VK_NULL_HANDLE) {
			vmaDestroyImage(context.allocator, map->image, map->allocation);
		}
	}
}

void drawMesh(VkCommandBuffer command, const GpuMesh& mesh) {
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(command, 0, 1, &mesh.vertex_buffer, &offset);
	vkCmdBindIndexBuffer(command, mesh.index_buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(command, mesh.index_count, 1, 0, 0, 0);
}

void renderShadowMap(VkCommandBuffer command, ShadowMap& map,
                     const math::Mat4& light_matrix, bool draw_geometry) {
	constexpr VkPipelineStageFlags depth_stages =
		VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	constexpr VkImageLayout attachment_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout sampled_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	VkImageMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = map.initialized ? VkAccessFlags(VK_ACCESS_SHADER_READ_BIT) : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = map.initialized ? sampled_layout : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = attachment_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.image,
		.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
	};
	vkCmdPipelineBarrier(command, map.initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
	                                              : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkRenderingAttachmentInfo attachment{
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = map.view,
		.imageLayout = attachment_layout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};
	const VkRenderingInfo rendering{
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { { 0, 0 }, shadow_extent },
		.layerCount = 1,
		.pDepthAttachment = &attachment,
	};
	vkCmdBeginRendering(command, &rendering);
	if (draw_geometry) {
		vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
		vkCmdSetDepthBias(command, shadows.constant_bias, 0.0f, shadows.slope_bias);
		vkCmdPushConstants(command, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
		                   sizeof(light_matrix), &light_matrix);
		for (int i = 0; i < max_objects; ++i) {
			const ObjectSettings& object = objects[i];
			if (!object.visible) {
				continue;
			}
			const auto& material = materials[size_t(object.material_index)];
			const uint32_t offset = uint32_t(VkDeviceSize(i) * model_uniform_stride);
			vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
			                        0, 1, &material.descriptor_set, 1, &offset);
			drawMesh(command, gpu_meshes[object.mesh_index]);
		}
	}
	vkCmdEndRendering(command);

	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = attachment_layout;
	barrier.newLayout = sampled_layout;
	vkCmdPipelineBarrier(command, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	map.initialized = true;
}

bool createMainPipeline() {
	vertex_shader_module = createShaderModule("shape.vert.spv");
	fragment_shader_module = createShaderModule("shape.frag.spv");
	if (vertex_shader_module == VK_NULL_HANDLE || fragment_shader_module == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader_module,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(mesh::Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(mesh::Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(mesh::Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(mesh::Vertex, tex_coord),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount =
			uint32_t(sizeof(vertex_attributes) / sizeof(vertex_attributes[0])),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkViewport viewport = { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
	const VkRect2D scissor = { { 0, 0 }, { 1, 1 } };

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &scissor,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState color_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = uint32_t(sizeof(dynamic_states) / sizeof(dynamic_states[0])),
		.pDynamicStates = dynamic_states,
	};

	const VkDescriptorSetLayout set_layouts[] = { scene_set_layout, material_set_layout };

	const VkPushConstantRange push_constant_range = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(ObjectPushConstants),
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range,
	};

	if (vkCreatePipelineLayout(graphics::internal::context.device, &layout_info,
	                           nullptr, &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create main pipeline layout\n";
		return false;
	}

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = uint32_t(sizeof(shader_stages) / sizeof(shader_stages[0])),
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = graphics::internal::context.render_pass,
		.subpass = 0,
	};

	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE,
	                              1, &pipeline_info, nullptr,
	                              &graphics_pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create main graphics pipeline\n";
		return false;
	}
	return true;
}

VkPipeline createDebugPipeline(VkPrimitiveTopology topology, bool depth_write) {
	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = debug_vertex_shader_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = debug_fragment_shader_module,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(DebugVertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(DebugVertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(DebugVertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount =
			uint32_t(sizeof(vertex_attributes) / sizeof(vertex_attributes[0])),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = topology,
	};

	const VkViewport viewport = { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
	const VkRect2D scissor = { { 0, 0 }, { 1, 1 } };

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &scissor,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};

	const VkPipelineColorBlendAttachmentState color_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = uint32_t(sizeof(dynamic_states) / sizeof(dynamic_states[0])),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = uint32_t(sizeof(shader_stages) / sizeof(shader_stages[0])),
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = debug_pipeline_layout,
		.renderPass = graphics::internal::context.render_pass,
		.subpass = 0,
	};

	VkPipeline pipeline = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE,
	                              1, &pipeline_info, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create debug pipeline\n";
		return VK_NULL_HANDLE;
	}
	return pipeline;
}

bool createDebugResources() {
	debug_vertex_shader_module = createShaderModule("debug.vert.spv");
	debug_fragment_shader_module = createShaderModule("debug.frag.spv");
	if (debug_vertex_shader_module == VK_NULL_HANDLE ||
	    debug_fragment_shader_module == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &scene_set_layout,
	};

	if (vkCreatePipelineLayout(graphics::internal::context.device, &layout_info,
	                           nullptr, &debug_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create debug pipeline layout\n";
		return false;
	}

	debug_triangle_pipeline = createDebugPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
	debug_line_pipeline = createDebugPipeline(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);

	return debug_triangle_pipeline != VK_NULL_HANDLE &&
	       debug_line_pipeline != VK_NULL_HANDLE;
}

void resetScene() {
	// 0 - animated neon dodecahedron with animated multi-sampling.
	objects[0] = {
		.visible = true,
		.mesh_index = mesh_dodecahedron,
		.material_index = 0,
		.position = { 0.0f, 0.0f, 0.0f },
		.rotation = { 0.0f, 0.0f, 0.0f },
		.scale = { 1.0f, 1.0f, 1.0f },
		.tint = { 1.0f, 1.0f, 1.0f },
		.specular_color = { 0.9f, 0.95f, 1.0f },
		.shininess = 96.0f,
		.specular_strength = 0.8f,
		.emissive_strength = 0.55f,
		.uv_scale = 1.0f,
		.nontrivial_sampling = true,
	};
	// 1 - brick dodecahedron.
	objects[1] = {
		.visible = true,
		.mesh_index = mesh_dodecahedron,
		.material_index = 1,
		.position = { -2.8f, -1.05f, -0.3f },
		.rotation = { 25.0f, 40.0f, 0.0f },
		.scale = { 0.5f, 0.5f, 0.5f },
		.tint = { 1.0f, 1.0f, 1.0f },
		.specular_color = { 1.0f, 0.8f, 0.6f },
		.shininess = 32.0f,
		.specular_strength = 0.55f,
		.emissive_strength = 0.0f,
		.uv_scale = 1.0f,
	};
	// 2 - marble dodecahedron.
	objects[2] = {
		.visible = true,
		.mesh_index = mesh_dodecahedron,
		.material_index = 3,
		.position = { 2.8f, -1.15f, 0.8f },
		.rotation = { -20.0f, -35.0f, 15.0f },
		.scale = { 0.42f, 0.42f, 0.42f },
		.tint = { 1.0f, 1.0f, 1.0f },
		.specular_color = { 1.0f, 1.0f, 1.0f },
		.shininess = 128.0f,
		.specular_strength = 0.9f,
		.emissive_strength = 0.0f,
		.uv_scale = 1.0f,
	};
	// 3 - stone floor.
	objects[3] = {
		.visible = true,
		.mesh_index = mesh_plane,
		.material_index = 5,
		.position = { 0.0f, -1.6f, 0.0f },
		.rotation = { 0.0f, 0.0f, 0.0f },
		.scale = { 30.0f, 1.0f, 30.0f },
		.tint = { 1.0f, 1.0f, 1.0f },
		.specular_color = { 1.0f, 1.0f, 1.0f },
		.shininess = 24.0f,
		.specular_strength = 0.45f,
		.emissive_strength = 0.0f,
		.uv_scale = 8.0f,
	};
	// 4 - metal wall with emissive circuit texture.
	objects[4] = {
		.visible = true,
		.mesh_index = mesh_plane,
		.material_index = 4,
		.position = { 0.0f, 3.4f, -8.0f },
		.rotation = { 90.0f, 0.0f, 0.0f },
		.scale = { 44.0f, 1.0f, 14.0f },
		.tint = { 1.0f, 1.0f, 1.0f },
		.specular_color = { 0.9f, 0.9f, 1.0f },
		.shininess = 64.0f,
		.specular_strength = 0.6f,
		.emissive_strength = 0.22f,
		.uv_scale = 4.0f,
	};

	animation = {};
	camera = {};
	sampling_time = 0.0f;

	lighting = {};
	shadows = {};
	lighting.ambient_intensity = 0.14f;
	lighting.directional_direction = { 0.35f, 0.75f, 0.55f };
	lighting.directional_intensity = 0.70f;
	lighting.point_lights = {
		{
			.enabled = true,
			.position = { 2.2f, 1.6f, 2.2f },
			.color = { 1.0f, 0.32f, 0.16f },
			.intensity = 2.2f,
		},
		{
			.enabled = true,
			.position = { -2.2f, 0.5f, 2.0f },
			.color = { 0.16f, 0.45f, 1.0f },
			.intensity = 1.6f,
		},
	};
	lighting.spot_lights = {
		{
			.enabled = true,
			.position = { 0.5f, 2.8f, 2.4f },
			.direction = { 0.0f, -1.0f, -0.45f },
			.color = { 0.55f, 0.8f, 1.0f },
			.intensity = 12.0f,
			.inner_angle_degrees = 14.0f,
			.outer_angle_degrees = 26.0f,
		},
	};
}

void updateAnimation() {
	const float delta_time = ImGui::GetIO().DeltaTime;
	sampling_time += delta_time;

	if (animation.playing) {
		animation.time += delta_time * animation.speed;
	}
}

void aimCameraAtOrigin() {
	const math::Vec3 direction =
		safeDirection(math::Vec3{ 0.0f, 0.0f, 0.0f } - camera.position,
		              { 0.0f, 0.0f, -1.0f });
	camera.pitch = std::asin(math::clamp(direction.y, -1.0f, 1.0f));
	camera.yaw = std::atan2(direction.x, -direction.z);
}

math::Vec3 cameraForward() {
	const float cos_pitch = std::cos(camera.pitch);
	return {
		cos_pitch * std::sin(camera.yaw),
		std::sin(camera.pitch),
		-cos_pitch * std::cos(camera.yaw),
	};
}

void addPointLight() {
	if (lighting.point_lights.size() >= max_point_lights) {
		return;
	}
	const float angle = float(lighting.point_lights.size()) * 1.4f;
	lighting.point_lights.push_back({
		.enabled = true,
		.position = { 2.4f * std::cos(angle), 1.8f, 2.4f * std::sin(angle) },
		.color = { 1.0f, 0.65f, 0.25f },
		.intensity = 2.2f,
	});
}

void addSpotLight() {
	if (lighting.spot_lights.size() >= max_spot_lights) {
		return;
	}
	lighting.spot_lights.push_back({
		.enabled = true,
		.position = { 0.5f, 2.8f, 2.4f },
		.direction = { 0.0f, -1.0f, -0.45f },
		.color = { 0.6f, 0.85f, 1.0f },
		.intensity = 3.0f,
		.inner_angle_degrees = 14.0f,
		.outer_angle_degrees = 26.0f,
	});
}

const char* meshName(int mesh_index) {
	return mesh_index == mesh_plane ? "Plane" : "Dodecahedron";
}

const char* textureName(int texture_index) {
	if (texture_index < 0 || texture_index >= int(textures.size())) {
		return "<none>";
	}
	const Texture& texture = textures[size_t(texture_index)];
	if (texture.path == "<black 1x1>") {
		return "black 1x1 fallback";
	}
	const size_t slash = texture.path.find_last_of('/');
	return slash == std::string::npos
		? texture.path.c_str()
		: texture.path.c_str() + slash + 1;
}

void drawTransformBlock(int index, bool allow_animation_note) {
	ImGui::PushID(index);
	ImGui::Checkbox("Visible", &objects[index].visible);
	ImGui::DragFloat3("Position", &objects[index].position.x, 0.02f, -20.0f, 20.0f, "%.2f");
	ImGui::DragFloat3("Rotation", &objects[index].rotation.x, 0.5f, -720.0f, 720.0f, "%.1f deg");
	ImGui::DragFloat3("Scale", &objects[index].scale.x, 0.01f, 0.02f, 20.0f, "%.2f");
	if (allow_animation_note) {
		ImGui::TextWrapped("Position and rotation above are the base transform; "
		                   "the trajectory animation is added on top.");
	}
	ImGui::PopID();
}

void drawSceneTab() {
	ImGui::SeparatorText("Projection");
	int projection_mode = camera.perspective ? 0 : 1;
	const char* projection_names[] = { "Perspective", "Orthographic" };
	if (ImGui::Combo("Mode", &projection_mode, projection_names, 2)) {
		camera.perspective = projection_mode == 0;
	}
	if (camera.perspective) {
		ImGui::SliderFloat("Field of view", &camera.fov_degrees, 20.0f, 100.0f, "%.1f deg");
	} else {
		ImGui::SliderFloat("Ortho half-height", &camera.ortho_scale, 1.0f, 12.0f, "%.2f");
	}
	ImGui::SliderFloat("Near plane", &camera.near_plane, 0.01f, 5.0f, "%.2f");
	ImGui::SliderFloat("Far plane", &camera.far_plane, 10.0f, 200.0f, "%.1f");

	ImGui::SeparatorText("Main object");
	drawTransformBlock(0, true);

	ImGui::SeparatorText("Trajectory animation (main object)");
	ImGui::Checkbox("Play", &animation.playing);
	ImGui::SameLine();
	if (ImGui::Button("Reset trajectory")) {
		animation.time = 0.0f;
	}
	ImGui::SliderFloat("Speed", &animation.speed, 0.0f, 3.0f, "%.2f");
	ImGui::SliderFloat("Trajectory radius", &animation.radius, 0.0f, 6.0f, "%.2f");
	ImGui::SliderFloat("Vertical amplitude", &animation.vertical_amplitude, 0.0f, 4.0f, "%.2f");
	ImGui::SliderFloat("Spin speed", &animation.spin_speed, 0.0f, 360.0f, "%.1f deg/s");
	ImGui::SliderFloat("Trajectory phase", &animation.phase, 0.0f, 2.0f * math::pi, "%.2f");
	ImGui::Text("Animation time: %.2f s", animation.time);

	ImGui::SeparatorText("Scene objects");
	for (int i = 1; i < max_objects; ++i) {
		ImGui::PushID(i);
		ImGui::Text("Object #%d - %s", i + 1, meshName(objects[i].mesh_index));
		ImGui::PopID();
		drawTransformBlock(i, false);
	}
}

void drawCameraTab() {
	ImGui::SeparatorText("Free-fly camera");
	ImGui::DragFloat3("Position", &camera.position.x, 0.05f, -30.0f, 30.0f, "%.2f");
	ImGui::SliderFloat("Yaw", &camera.yaw, -math::pi, math::pi, "%.2f rad");
	ImGui::SliderFloat("Pitch", &camera.pitch, -1.5f, 1.5f, "%.2f rad");
	ImGui::SliderFloat("Field of view", &camera.fov_degrees, 20.0f, 100.0f, "%.1f deg");
	ImGui::SliderFloat("Near plane", &camera.near_plane, 0.01f, 5.0f, "%.2f");
	ImGui::SliderFloat("Far plane", &camera.far_plane, 10.0f, 200.0f, "%.1f");

	if (ImGui::Button("Look at origin")) {
		aimCameraAtOrigin();
	}
	ImGui::SameLine();
	if (ImGui::Button("Reset camera")) {
		camera = {};
	}

	const math::Vec3 forward = cameraForward();
	ImGui::Text("Forward: %.2f, %.2f, %.2f", forward.x, forward.y, forward.z);
}

void drawMaterialsTab() {
	ImGui::TextWrapped("Each material owns its own descriptor set with the albedo, "
	                   "specular and emissive images. The model data comes from a "
	                   "single dynamic uniform buffer; its offset is passed when the "
	                   "descriptor set is bound.");

	for (int i = 0; i < max_objects; ++i) {
		ObjectSettings& object = objects[i];
		ImGui::PushID(i);
		ImGui::SeparatorText((std::string("Object #") + std::to_string(i + 1) +
		                      " - " + meshName(object.mesh_index)).c_str());

		int material_index = object.material_index;
		const char* preview = materials[size_t(material_index)].name.c_str();
		if (ImGui::BeginCombo("Albedo material", preview)) {
			for (int m = 0; m < material_count; ++m) {
				const bool selected = (m == material_index);
				if (ImGui::Selectable(materials[size_t(m)].name.c_str(), selected)) {
					object.material_index = m;
				}
				if (selected) {
					ImGui::SetItemDefaultFocus();
				}
			}
			ImGui::EndCombo();
		}

		const Material& material = materials[size_t(object.material_index)];
		ImGui::Text("Albedo:   %s", textureName(material.albedo_texture));
		ImGui::Text("Specular: %s", textureName(material.specular_texture));
		ImGui::Text("Emissive: %s", textureName(material.emissive_texture));

		ImGui::ColorEdit3("Tint", &object.tint.x);
		ImGui::SliderFloat("UV scale", &object.uv_scale, 0.25f, 12.0f, "%.2f");
		ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 256.0f, "%.1f");
		ImGui::SliderFloat("Specular strength", &object.specular_strength, 0.0f, 2.0f, "%.2f");
		ImGui::SliderFloat("Emissive strength", &object.emissive_strength, 0.0f, 2.0f, "%.2f");

		if (i == 0) {
			ImGui::Checkbox("Animated multi-sampling (push constant)",
			                &object.nontrivial_sampling);
			ImGui::TextDisabled("Samples the same albedo image with several "
			                    "time-dependent UV sets and modulates its color.");
		}

		ImGui::PopID();
	}
}

void drawTexturesTab() {
	ImGui::Text("Textures loaded from the filesystem: %zu", textures.size());

	if (ImGui::BeginTable("##textures", 4,
	                      ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
	                      ImGuiTableFlags_SizingStretchProp)) {
		ImGui::TableSetupColumn("Texture");
		ImGui::TableSetupColumn("Size");
		ImGui::TableSetupColumn("Format");
		ImGui::TableSetupColumn("Path");
		ImGui::TableHeadersRow();

		for (const Texture& texture : textures) {
			ImGui::TableNextRow();
			ImGui::TableNextColumn();
			ImGui::TextUnformatted(textureName(int(&texture - textures.data())));
			ImGui::TableNextColumn();
			ImGui::Text("%u x %u", texture.width, texture.height);
			ImGui::TableNextColumn();
			ImGui::TextUnformatted(texture.srgb ? "RGBA8 sRGB" : "RGBA8 UNORM");
			ImGui::TableNextColumn();
			ImGui::TextUnformatted(texture.path.c_str());
		}
		ImGui::EndTable();
	}

	ImGui::SeparatorText("Materials and their descriptor sets");
	for (const Material& material : materials) {
		ImGui::BulletText("%s -> albedo %s, specular %s, emissive %s",
		                  material.name.c_str(),
		                  textureName(material.albedo_texture),
		                  textureName(material.specular_texture),
		                  textureName(material.emissive_texture));
	}
}

void drawLightsTab() {
	ImGui::Checkbox("Show light source helpers", &lighting.show_light_sources);

	ImGui::SeparatorText("Global ambient light");
	ImGui::ColorEdit3("Ambient color", &lighting.ambient_color.x);
	ImGui::SliderFloat("Ambient intensity", &lighting.ambient_intensity, 0.0f, 1.0f, "%.2f");

	ImGui::SeparatorText("Directional light");
	ImGui::DragFloat3("Direction to light", &lighting.directional_direction.x,
	                  0.01f, -5.0f, 5.0f, "%.2f");
	ImGui::ColorEdit3("Directional color", &lighting.directional_color.x);
	ImGui::SliderFloat("Directional intensity", &lighting.directional_intensity,
	                   0.0f, 3.0f, "%.2f");

	ImGui::SeparatorText("Point lights (storage buffer)");
	ImGui::Text("%zu / %u", lighting.point_lights.size(), max_point_lights);
	ImGui::SameLine();
	if (lighting.point_lights.size() < max_point_lights) {
		if (ImGui::Button("Add point light")) {
			addPointLight();
		}
	} else {
		ImGui::TextDisabled("Limit reached");
	}

	ImGui::BeginChild("point_lights", ImVec2(0.0f, 210.0f), true);
	int point_to_remove = -1;
	for (int i = 0; i < int(lighting.point_lights.size()); ++i) {
		auto& light = lighting.point_lights[size_t(i)];
		ImGui::PushID(i);

		const bool open = ImGui::TreeNodeEx("##point_light",
			ImGuiTreeNodeFlags_DefaultOpen, "Point light %d", i + 1);
		ImGui::SameLine();
		if (ImGui::SmallButton("Remove")) {
			point_to_remove = i;
		}

		if (open) {
			ImGui::Checkbox("Enabled", &light.enabled);
			ImGui::DragFloat3("Position", &light.position.x, 0.02f, -30.0f, 30.0f, "%.2f");
			ImGui::ColorEdit3("Color", &light.color.x);
			ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 60.0f, "%.1f");
			ImGui::TreePop();
		}
		ImGui::PopID();
	}
	ImGui::EndChild();

	if (point_to_remove >= 0) {
		lighting.point_lights.erase(lighting.point_lights.begin() + point_to_remove);
	}

	ImGui::SeparatorText("Spot lights (storage buffer)");
	ImGui::Text("%zu / %u", lighting.spot_lights.size(), max_spot_lights);
	ImGui::SameLine();
	if (lighting.spot_lights.size() < max_spot_lights) {
		if (ImGui::Button("Add spot light")) {
			addSpotLight();
		}
	} else {
		ImGui::TextDisabled("Limit reached");
	}

	ImGui::BeginChild("spot_lights", ImVec2(0.0f, 280.0f), true);
	int spot_to_remove = -1;
	for (int i = 0; i < int(lighting.spot_lights.size()); ++i) {
		auto& light = lighting.spot_lights[size_t(i)];
		ImGui::PushID(i);

		const bool open = ImGui::TreeNodeEx("##spot_light",
			ImGuiTreeNodeFlags_DefaultOpen, "Spot light %d", i + 1);
		ImGui::SameLine();
		if (ImGui::SmallButton("Remove")) {
			spot_to_remove = i;
		}

		if (open) {
			ImGui::Checkbox("Enabled", &light.enabled);
			ImGui::DragFloat3("Position", &light.position.x, 0.02f, -30.0f, 30.0f, "%.2f");
			ImGui::DragFloat3("Direction", &light.direction.x, 0.01f, -5.0f, 5.0f, "%.2f");
			ImGui::ColorEdit3("Color", &light.color.x);
			ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 80.0f, "%.1f");
			ImGui::SliderFloat("Inner angle", &light.inner_angle_degrees, 1.0f, 80.0f, "%.1f deg");
			ImGui::SliderFloat("Outer angle", &light.outer_angle_degrees, 1.0f, 85.0f, "%.1f deg");

			if (light.outer_angle_degrees <= light.inner_angle_degrees) {
				light.outer_angle_degrees = light.inner_angle_degrees + 0.5f;
			}
			light.outer_angle_degrees = math::clamp(light.outer_angle_degrees, 1.0f, 85.0f);
			ImGui::TreePop();
		}
		ImGui::PopID();
	}
	ImGui::EndChild();

	if (spot_to_remove >= 0) {
		lighting.spot_lights.erase(lighting.spot_lights.begin() + spot_to_remove);
	}
}

void drawShadowsTab() {
	ImGui::Checkbox("Sun shadows", &shadows.sun_enabled);
	ImGui::Checkbox("First enabled spotlight casts shadows", &shadows.spot_enabled);
	ImGui::SliderFloat("Sun coverage width", &shadows.sun_width, 4.0f, 50.0f, "%.1f units");
	ImGui::Text("Sun coverage area: %.1f square units", shadows.sun_width * shadows.sun_width);
	ImGui::SliderFloat("Constant depth bias", &shadows.constant_bias, 0.0f, 12.0f, "%.2f");
	ImGui::SliderFloat("Slope depth bias", &shadows.slope_bias, 0.0f, 8.0f, "%.2f");
}

void drawInterface() {
	ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(440.0f, 550.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Laboratory 4 - Shadow Mapping");

	ImGui::TextUnformatted("Variant 10: regular dodecahedron");
	ImGui::Text("FPS: %.1f | Textures: %zu | Materials: %d",
	            ImGui::GetIO().Framerate, textures.size(), material_count);

	if (ImGui::BeginTabBar("lab4_tabs")) {
		if (ImGui::BeginTabItem("Shadows")) {
			drawShadowsTab();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Scene")) {
			drawSceneTab();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Camera")) {
			drawCameraTab();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Materials")) {
			drawMaterialsTab();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Textures")) {
			drawTexturesTab();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Lights")) {
			drawLightsTab();
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}

	ImGui::Separator();
	if (ImGui::Button("Reset scene")) {
		resetScene();
	}
	ImGui::End();
}

math::Mat4 buildProjection(float aspect) {
	if (camera.perspective) {
		return math::perspective(math::radians(camera.fov_degrees), aspect,
		                         camera.near_plane, camera.far_plane);
	}
	const float half_height = camera.ortho_scale;
	const float half_width = half_height * aspect;
	return math::orthographic(-half_width, half_width,
	                          -half_height, half_height,
	                          camera.near_plane, camera.far_plane);
}

math::Vec3 lightUp(const math::Vec3& direction) {
	return std::abs(direction.y) > 0.99f
		? math::Vec3{ 0.0f, 0.0f, 1.0f }
		: math::Vec3{ 0.0f, 1.0f, 0.0f };
}

void updateSceneUniform(const math::Mat4& view_projection, const math::Vec3& eye) {
	SceneUniform uniform{};
	uniform.view_projection = view_projection;
	uniform.camera_position[0] = eye.x;
	uniform.camera_position[1] = eye.y;
	uniform.camera_position[2] = eye.z;
	uniform.camera_position[3] = 1.0f;

	uniform.ambient_color[0] = lighting.ambient_color.x;
	uniform.ambient_color[1] = lighting.ambient_color.y;
	uniform.ambient_color[2] = lighting.ambient_color.z;
	uniform.ambient_color[3] = lighting.ambient_intensity;

	const math::Vec3 direction =
		safeDirection(lighting.directional_direction, { 0.0f, 1.0f, 0.0f });
	const float half_width = shadows.sun_width * 0.5f;
	const math::Vec3 center{ 0.0f, -0.5f, 0.0f };
	uniform.sun_view_projection =
		math::orthographic(-half_width, half_width, -half_width, half_width, 0.1f, 50.0f) *
		math::lookAt(center + direction * 24.0f, center, lightUp(direction));
	uniform.shadow_options[0] = shadows.sun_enabled ? 1.0f : 0.0f;
	uniform.shadow_options[1] = -1.0f;
	uniform.directional_direction[0] = direction.x;
	uniform.directional_direction[1] = direction.y;
	uniform.directional_direction[2] = direction.z;
	uniform.directional_direction[3] = lighting.directional_intensity;

	uniform.directional_color[0] = lighting.directional_color.x;
	uniform.directional_color[1] = lighting.directional_color.y;
	uniform.directional_color[2] = lighting.directional_color.z;
	uniform.directional_color[3] = 1.0f;

	uint32_t point_count = 0;
	for (const auto& light : lighting.point_lights) {
		if (!light.enabled || point_count >= max_point_lights) {
			continue;
		}
		PointLightGpu& gpu = point_light_mapped[point_count++];
		gpu.position[0] = light.position.x;
		gpu.position[1] = light.position.y;
		gpu.position[2] = light.position.z;
		gpu.position[3] = 1.0f;
		gpu.color_intensity[0] = light.color.x;
		gpu.color_intensity[1] = light.color.y;
		gpu.color_intensity[2] = light.color.z;
		gpu.color_intensity[3] = light.intensity;
	}

	uint32_t spot_count = 0;
	for (const auto& light : lighting.spot_lights) {
		if (!light.enabled || spot_count >= max_spot_lights) {
			continue;
		}
		SpotLightGpu& gpu = spot_light_mapped[spot_count++];
		const math::Vec3 spot_direction =
			safeDirection(light.direction, { 0.0f, -1.0f, 0.0f });
		const float inner = math::radians(math::clamp(light.inner_angle_degrees, 1.0f, 80.0f));
		const float outer = math::radians(math::clamp(light.outer_angle_degrees, 1.0f, 85.0f));

		if (shadows.spot_enabled && spot_count == 1) {
			uniform.spot_view_projection = math::perspective(2.0f * outer, 1.0f, 0.05f, 60.0f) *
				math::lookAt(light.position, light.position + spot_direction, lightUp(spot_direction));
			uniform.shadow_options[1] = 0.0f;
		}

		gpu.position_intensity[0] = light.position.x;
		gpu.position_intensity[1] = light.position.y;
		gpu.position_intensity[2] = light.position.z;
		gpu.position_intensity[3] = light.intensity;
		gpu.direction_inner_cos[0] = spot_direction.x;
		gpu.direction_inner_cos[1] = spot_direction.y;
		gpu.direction_inner_cos[2] = spot_direction.z;
		gpu.direction_inner_cos[3] = std::cos(inner);
		gpu.color_outer_cos[0] = light.color.x;
		gpu.color_outer_cos[1] = light.color.y;
		gpu.color_outer_cos[2] = light.color.z;
		gpu.color_outer_cos[3] = std::cos(outer);
	}

	uniform.light_counts[0] = float(point_count);
	uniform.light_counts[1] = float(spot_count);
	uniform.light_counts[2] = float(max_point_lights);
	uniform.light_counts[3] = float(max_spot_lights);

	std::memcpy(scene_uniform_mapped, &uniform, sizeof(uniform));
}

void updateModelUniforms() {
	for (int i = 0; i < max_objects; ++i) {
		math::Vec3 position = objects[i].position;
		math::Vec3 rotation = objects[i].rotation;

		if (i == 0) {
			position = position + animation.trajectoryOffset();
			rotation = rotation + animation.spinOffset();
		}

		ModelUniform uniform{};
		uniform.model = math::compose(position, rotation, objects[i].scale);
		uniform.tint[0] = objects[i].tint.x;
		uniform.tint[1] = objects[i].tint.y;
		uniform.tint[2] = objects[i].tint.z;
		uniform.tint[3] = 1.0f;
		uniform.specular_color[0] = objects[i].specular_color.x;
		uniform.specular_color[1] = objects[i].specular_color.y;
		uniform.specular_color[2] = objects[i].specular_color.z;
		uniform.specular_color[3] = objects[i].specular_strength;
		uniform.material[0] = objects[i].shininess;
		uniform.material[1] = objects[i].emissive_strength;
		uniform.material[2] = objects[i].uv_scale;
		uniform.material[3] = 1.0f;

		std::memcpy(model_uniform_mapped + VkDeviceSize(i) * model_uniform_stride,
		            &uniform, sizeof(uniform));
	}
}

void updateDebugGeometry() {
	std::vector<DebugVertex> triangle_vertices;
	std::vector<DebugVertex> line_vertices;

	if (lighting.show_light_sources) {
		for (const auto& light : lighting.point_lights) {
			if (light.enabled) {
				appendCube(triangle_vertices, light.position, 0.07f,
				           lightMarkerColor(light.color));
			}
		}

		for (const auto& light : lighting.spot_lights) {
			if (!light.enabled) {
				continue;
			}
			appendCube(triangle_vertices, light.position, 0.09f,
			           lightMarkerColor(light.color));
			appendSpotCone(line_vertices, light, light.outer_angle_degrees,
			               { 1.0f, 1.0f, 1.0f }, true);
			appendSpotCone(line_vertices, light, light.inner_angle_degrees,
			               { 0.45f, 0.45f, 0.45f }, false);
		}
	}

	triangle_vertices.resize(std::min<size_t>(triangle_vertices.size(),
	                                          max_debug_triangle_vertices));
	line_vertices.resize(std::min<size_t>(line_vertices.size(),
	                                      max_debug_line_vertices));

	debug_triangle_vertex_count = uint32_t(triangle_vertices.size());
	debug_line_vertex_count = uint32_t(line_vertices.size());

	if (!triangle_vertices.empty()) {
		std::memcpy(debug_triangle_mapped, triangle_vertices.data(),
		            triangle_vertices.size() * sizeof(DebugVertex));
	}
	if (!line_vertices.empty()) {
		std::memcpy(debug_line_mapped, line_vertices.data(),
		            line_vertices.size() * sizeof(DebugVertex));
	}
}

} // namespace

bool initialize() {
	resetScene();

	const VkCommandPoolCreateInfo command_pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.queueFamilyIndex = graphics::internal::context.graphics_queue_index,
	};

	if (vkCreateCommandPool(graphics::internal::context.device, &command_pool_info,
	                        nullptr, &upload_command_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create upload command pool\n";
		return false;
	}

	stbi_set_flip_vertically_on_load(1);

	if (!createTextureSampler()) {
		return false;
	}
	if (!buildMaterials()) {
		return false;
	}
	if (!createDescriptorLayoutsAndPool()) {
		return false;
	}
	if (!createBuffers()) {
		return false;
	}
	if (!createShadowResources()) {
		std::cerr << "Failed to create shadow resources\n";
		return false;
	}
	if (!allocateDescriptors()) {
		return false;
	}
	if (!createMeshes()) {
		return false;
	}
	if (!createMainPipeline()) {
		return false;
	}
	if (!createDebugResources()) {
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;

	vkQueueWaitIdle(context.graphics_queue);
	destroyShadowResources();

	if (graphics_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
	}
	if (debug_triangle_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, debug_triangle_pipeline, nullptr);
	}
	if (debug_line_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, debug_line_pipeline, nullptr);
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	}
	if (debug_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, debug_pipeline_layout, nullptr);
	}
	if (vertex_shader_module != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader_module, nullptr);
	}
	if (fragment_shader_module != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, fragment_shader_module, nullptr);
	}
	if (debug_vertex_shader_module != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, debug_vertex_shader_module, nullptr);
	}
	if (debug_fragment_shader_module != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, debug_fragment_shader_module, nullptr);
	}

	for (GpuMesh& gpu_mesh : gpu_meshes) {
		if (gpu_mesh.vertex_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, gpu_mesh.vertex_buffer,
			                 gpu_mesh.vertex_allocation);
		}
		if (gpu_mesh.index_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, gpu_mesh.index_buffer,
			                 gpu_mesh.index_allocation);
		}
	}

	if (model_uniform_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, model_uniform_buffer,
		                 model_uniform_allocation);
	}
	if (scene_uniform_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, scene_uniform_buffer,
		                 scene_uniform_allocation);
	}
	if (point_light_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, point_light_buffer,
		                 point_light_allocation);
	}
	if (spot_light_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, spot_light_buffer,
		                 spot_light_allocation);
	}
	if (debug_triangle_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, debug_triangle_buffer,
		                 debug_triangle_allocation);
	}
	if (debug_line_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, debug_line_buffer,
		                 debug_line_allocation);
	}

	for (Texture& texture : textures) {
		if (texture.view != VK_NULL_HANDLE) {
			vkDestroyImageView(context.device, texture.view, nullptr);
		}
		if (texture.image != VK_NULL_HANDLE) {
			vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		}
	}
	textures.clear();

	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
	}
	if (upload_command_pool != VK_NULL_HANDLE) {
		vkDestroyCommandPool(context.device, upload_command_pool, nullptr);
	}

	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	}
	if (material_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, material_set_layout, nullptr);
	}
	if (scene_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
	}
}

void update(double time) {
	(void)time;
	updateAnimation();
	drawInterface();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	const float aspect = context.swapchain_extent.height == 0
		? 1.0f
		: float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

	const math::Vec3 eye = camera.position;
	const math::Vec3 forward = cameraForward();
	const math::Mat4 view = math::lookAt(eye, eye + forward, { 0.0f, 1.0f, 0.0f });
	const math::Mat4 projection_matrix = buildProjection(aspect);
	const math::Mat4 view_projection = projection_matrix * view;

	updateSceneUniform(view_projection, eye);
	updateModelUniforms();
	updateDebugGeometry();

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkResetCommandBuffer(fd.command_buffer, 0);
	vkBeginCommandBuffer(fd.command_buffer, &begin);

	renderShadowMap(fd.command_buffer, sun_map, scene_uniform_mapped->sun_view_projection,
	                shadows.sun_enabled);
	renderShadowMap(fd.command_buffer, spot_map, scene_uniform_mapped->spot_view_projection,
	                scene_uniform_mapped->shadow_options[1] >= 0.0f);

	const VkClearValue clear_values[] = {
		{ .color = {{ 0.02f, 0.025f, 0.04f, 1.0f }} },
		{ .depthStencil = { 1.0f, 0 } },
	};

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = uint32_t(sizeof(clear_values) / sizeof(clear_values[0])),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = float(context.swapchain_extent.height),
		.width = float(context.swapchain_extent.width),
		.height = -float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = context.swapchain_extent,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);

	for (int i = 0; i < max_objects; ++i) {
		if (!objects[i].visible) {
			continue;
		}

		const Material& material = materials[size_t(objects[i].material_index)];
		const GpuMesh& gpu_mesh = gpu_meshes[objects[i].mesh_index];

		// The dynamic offset selects this object's ModelUniform from the
		// shared dynamic uniform buffer.
		const uint32_t dynamic_offset = uint32_t(VkDeviceSize(i) * model_uniform_stride);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 1, 1, &material.descriptor_set,
		                        1, &dynamic_offset);

		const ObjectPushConstants push_constants = {
			.flags = objects[i].nontrivial_sampling ? push_flag_animated_sampling : 0u,
			.time = sampling_time,
			.emissive_scale = 1.0f,
			.padding = 0.0f,
		};
		vkCmdPushConstants(fd.command_buffer, pipeline_layout,
		                   VK_SHADER_STAGE_FRAGMENT_BIT, 0,
		                   sizeof(push_constants), &push_constants);

		drawMesh(fd.command_buffer, gpu_mesh);
	}

	const VkDeviceSize vertex_buffer_offset = 0;

	if (debug_triangle_vertex_count > 0) {
		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                  debug_triangle_pipeline);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        debug_pipeline_layout, 0, 1, &scene_descriptor_set,
		                        0, nullptr);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &debug_triangle_buffer,
		                       &vertex_buffer_offset);
		vkCmdDraw(fd.command_buffer, debug_triangle_vertex_count, 1, 0, 0);
	}

	if (debug_line_vertex_count > 0) {
		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                  debug_line_pipeline);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        debug_pipeline_layout, 0, 1, &scene_descriptor_set,
		                        0, nullptr);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &debug_line_buffer,
		                       &vertex_buffer_offset);
		vkCmdDraw(fd.command_buffer, debug_line_vertex_count, 1, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
