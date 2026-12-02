#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform ModelUniform {
	mat4 model;
} object;

layout(push_constant) uniform LightTransform {
	mat4 viewProjection;
} light;

void main() {
	gl_Position = light.viewProjection * object.model * vec4(inPosition, 1.0);
}
