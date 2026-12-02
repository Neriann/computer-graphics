#version 450

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;

layout(set = 0, binding = 0) uniform SceneUniform {
	mat4 viewProjection;
	vec4 cameraPosition;
	vec4 ambientColor;
	vec4 directionalDirection;
	vec4 directionalColor;
	vec4 lightCounts;
	mat4 sunViewProjection;
	mat4 spotViewProjection;
	vec4 shadowOptions;
} scene;

layout(set = 1, binding = 0) uniform ModelUniform {
	mat4 model;
	vec4 tint;
	vec4 specularColor;
	vec4 material; // x - shininess, y - emissive strength, z - UV scale
} model;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;

// Only flags and animation parameters live in push constants. Object
// properties (transform, tint, material) come from the dynamic uniform buffer.
layout(push_constant) uniform PushConstants {
	uint flags;          // bit 0: animated multi-sample of the albedo texture
	float time;          // seconds, used by the animated sampling
	float emissiveScale; // additional global emissive multiplier
	float padding;
} pushConstants;

struct PointLight {
	vec4 position;
	vec4 colorIntensity;
};

struct SpotLight {
	vec4 positionIntensity;
	vec4 directionInnerCos;
	vec4 colorOuterCos;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
	PointLight lights[];
} pointLights;

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
	SpotLight lights[];
} spotLights;

layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadowMap;

layout(location = 0) out vec4 outColor;

// The depth pass uses a positive-height viewport. Its depth is already [0, 1].
float shadowVisibility(sampler2DShadow shadowMap, mat4 lightMatrix, vec3 worldPosition) {
	vec4 clip = lightMatrix * vec4(worldPosition, 1.0);
	if (clip.w <= 0.0) {
		return 1.0;
	}

	vec3 projected = clip.xyz / clip.w;
	vec2 uv = projected.xy * 0.5 + 0.5;
	if (projected.z <= 0.0 || projected.z >= 1.0 ||
	    any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) {
		return 1.0;
	}

	vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
	float visibility = 0.0;
	for (int y = -1; y <= 1; ++y) {
		for (int x = -1; x <= 1; ++x) {
			visibility += textureLod(shadowMap, vec3(uv + vec2(x, y) * texel, projected.z), 0.0);
		}
	}
	return visibility / 9.0;
}

// Samples the same albedo image several times with different, time-dependent
// texture coordinates and modulates the result with an animated color. This is
// enabled by the push-constant flag instead of a new model uniform field.
vec3 sampleAlbedo(vec2 uv) {
	vec3 color = texture(albedoTexture, uv).rgb;

	if ((pushConstants.flags & 1u) != 0u) {
		const float time = pushConstants.time;

		vec2 centered = uv - 0.5;
		float angle = time * 0.55;
		mat2 rotation = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));

		vec3 layer_a = texture(albedoTexture,
			uv * 2.30 + vec2(time * 0.11, time * 0.07)).rgb;
		vec3 layer_b = texture(albedoTexture,
			rotation * centered * 1.70 + 0.5).rgb;
		vec3 layer_c = texture(albedoTexture,
			uv * 5.10 + vec2(-time * 0.09, time * 0.13)).rgb;

		float weight_a = 0.5 + 0.5 * sin(time * 1.10);
		float weight_b = 0.5 + 0.5 * sin(time * 0.70 + 2.00);
		float weight_c = 0.5 + 0.5 * sin(time * 1.50 + 4.00);

		color = color * 0.55
			+ layer_a * (0.20 + 0.20 * weight_a)
			+ layer_b * (0.15 + 0.20 * weight_b)
			+ layer_c * (0.10 * weight_c);

		// Color modulation of the sampled image.
		vec3 modulation = 0.5 + 0.5 * cos(time * 1.30 + vec3(0.0, 2.1, 4.2));
		color *= mix(vec3(1.0), modulation, 0.55);
	}

	return color;
}

vec3 blinnPhong(vec3 normal, vec3 view_direction, vec3 light_direction,
                vec3 light_color, float intensity, vec3 albedo,
                vec3 specular_color, float shininess) {
	float n_dot_l = max(dot(normal, light_direction), 0.0);
	if (n_dot_l <= 0.0) {
		return vec3(0.0);
	}

	vec3 half_vector = normalize(light_direction + view_direction);
	float n_dot_h = max(dot(normal, half_vector), 0.0);
	vec3 diffuse = albedo * n_dot_l;
	vec3 specular = specular_color * pow(n_dot_h, shininess);
	return (diffuse + specular) * light_color * intensity;
}

void main() {
	vec3 normal = normalize(fragNormal);
	vec3 view_direction = normalize(scene.cameraPosition.xyz - fragWorldPosition);

	vec2 uv = fragTexCoord * model.material.z;

	vec3 albedo = sampleAlbedo(uv) * model.tint.rgb;

	// The specular texture decides which parts of the surface are glossy.
	// Materials without a specular texture use a one-pixel black fallback,
	// therefore their specular term becomes zero.
	float specular_mask = texture(specularTexture, uv).r;
	vec3 specular_color = model.specularColor.rgb *
	                      model.specularColor.w * specular_mask;

	const float shininess = max(model.material.x, 1.0);

	vec3 color = albedo * scene.ambientColor.rgb * scene.ambientColor.w;

	// Directional light.
	vec3 directional_l = normalize(scene.directionalDirection.xyz);
	float sunVisibility = 1.0;
	if (scene.shadowOptions.x > 0.0 && scene.directionalDirection.w > 0.0 &&
	    dot(normal, directional_l) > 0.0) {
		sunVisibility = shadowVisibility(sunShadowMap, scene.sunViewProjection, fragWorldPosition);
	}
	color += sunVisibility * blinnPhong(normal, view_direction, directional_l,
	                    scene.directionalColor.rgb, scene.directionalDirection.w,
	                    albedo, specular_color, shininess);

	// Point lights, inverse-square attenuation.
	const int point_count = int(scene.lightCounts.x);
	for (int i = 0; i < point_count; ++i) {
		vec3 to_light = pointLights.lights[i].position.xyz - fragWorldPosition;
		float distance_squared = max(dot(to_light, to_light), 0.001);
		vec3 light_direction = to_light * inversesqrt(distance_squared); // normalize
		float attenuation = 1.0 / distance_squared; // I ~ 1/r^2

		color += blinnPhong(normal, view_direction, light_direction,
		                    pointLights.lights[i].colorIntensity.rgb,
		                    pointLights.lights[i].colorIntensity.w,
		                    albedo, specular_color, shininess) * attenuation;
	}

	// Spot lights, inverse-square attenuation plus soft angular falloff.
	const int spot_count = int(scene.lightCounts.y);
	for (int i = 0; i < spot_count; ++i) {
		vec3 to_light = spotLights.lights[i].positionIntensity.xyz - fragWorldPosition;
		float distance_squared = max(dot(to_light, to_light), 0.001);
		float distance = sqrt(distance_squared);
		vec3 light_direction = to_light / distance;

		vec3 spot_direction = normalize(spotLights.lights[i].directionInnerCos.xyz);
		float cos_angle = dot(-light_direction, spot_direction);
		float inner_cos = spotLights.lights[i].directionInnerCos.w;
		float outer_cos = spotLights.lights[i].colorOuterCos.w;
		float cone = smoothstep(outer_cos, inner_cos, cos_angle);
		float attenuation = cone / distance_squared;
		if (i == int(scene.shadowOptions.y) && cone > 0.0 && dot(normal, light_direction) > 0.0) {
			attenuation *= shadowVisibility(spotShadowMap, scene.spotViewProjection, fragWorldPosition);
		}

		color += blinnPhong(normal, view_direction, light_direction,
		                    spotLights.lights[i].colorOuterCos.rgb,
		                    spotLights.lights[i].positionIntensity.w,
		                    albedo, specular_color, shininess) * attenuation;
	}

	// Emissive light bypasses Blinn-Phong entirely: it is added after all
	// lighting, so a glowing object stays visible in darkness.
	vec3 emissive = texture(emissiveTexture, uv).rgb *
	                model.material.y * pushConstants.emissiveScale;
	color += emissive;

	outColor = vec4(color, 1.0);
}
