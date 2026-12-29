"""OpenGL 4.1 Core 企业级产品影棚着色器（线性空间 GGX PBR、PCF 软阴影、AgX/ACES 色调映射与剖切）。"""

from __future__ import annotations

from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

BG_VERT = """#version 410 core
out vec2 vUv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    vUv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.999, 1.0);
}
"""

BG_FRAG = """#version 410 core
in vec2 vUv;
uniform vec3 uBgCenter;
uniform vec3 uBgEdge;
out vec4 FragColor;

void main() {
    vec2 p = (vUv - vec2(0.50, 0.56)) * vec2(1.08, 1.12);
    float r = length(p);
    // 影棚无缝背景墙：柔和径向光域 + 极轻微的垂直落地明暗。
    float vign = smoothstep(0.05, 0.92, r);
    float vertical = smoothstep(0.0, 0.85, vUv.y);
    vec3 col = mix(uBgCenter, uBgEdge, vign * 0.82 + (1.0 - vertical) * 0.18);
    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

SHADOW_VERT = """#version 410 core
layout(location=0) in vec3 aPos;
layout(location=2) in vec3 aWeights;
uniform mat4 uModel;
uniform mat4 uBones[3];
uniform int uSkinned;
uniform mat4 uLightVP;

void main() {
    mat4 model = uModel;
    if (uSkinned == 1) {
        model = aWeights.x * uBones[0] + aWeights.y * uBones[1] + aWeights.z * uBones[2];
    }
    gl_Position = uLightVP * (model * vec4(aPos, 1.0));
}
"""

SHADOW_FRAG = """#version 410 core
out float FragDepthOut;
void main() {
    FragDepthOut = gl_FragCoord.z;
}
"""

SOLID_STUDIO_VERT = """#version 410 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec3 aWeights;
layout(location=3) in float aAO;

uniform mat4 uModel;
uniform mat4 uBones[3];
uniform int uSkinned;
uniform mat4 uViewProj;
uniform mat4 uLightVP;

out vec3 vWorldPos;
out vec3 vLocalPos;
out vec3 vNormal;
out float vAO;
out vec4 vLightSpacePos;

void main() {
    mat4 model = uModel;
    if (uSkinned == 1) {
        model = aWeights.x * uBones[0] + aWeights.y * uBones[1] + aWeights.z * uBones[2];
    }
    vec4 world = model * vec4(aPos, 1.0);
    vWorldPos = world.xyz;
    vLocalPos = aPos;
    vNormal = normalize(transpose(inverse(mat3(model))) * aNormal);
    vAO = aAO;
    vLightSpacePos = uLightVP * world;
    gl_Position = uViewProj * world;
}
"""

SOLID_STUDIO_FRAG = """#version 410 core
in vec3 vWorldPos;
in vec3 vLocalPos;
in vec3 vNormal;
in float vAO;
in vec4 vLightSpacePos;

uniform vec3 uCameraPos;
uniform vec3 uColor;
uniform vec3 uJacketColor;
uniform float uCollarY;
uniform float uAlpha;
uniform float uRoughness;
uniform float uMetallic;
uniform float uClearcoat;
uniform float uEmission;
uniform float uGhost;
uniform float uIsFloor;
uniform float uIsDark;
uniform float uCutaway;
uniform float uCutawaySign;
uniform vec3 uAlertRimColor;
uniform float uAlertRimStrength;
uniform float uTime;
uniform sampler2D uShadowMap;
uniform int uUseShadow;

out vec4 FragColor;

const float PI = 3.14159265359;

vec3 toLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float distributionGGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometrySchlickGGX(float NdotV, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometrySmith(float NdotV, float NdotL, float rough) {
    return geometrySchlickGGX(NdotV, rough) * geometrySchlickGGX(NdotL, rough);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float bayer4(ivec2 p) {
    int idx = (p.y & 3) * 4 + (p.x & 3);
    const float m[16] = float[16](
        0.0/16.0,  8.0/16.0,  2.0/16.0, 10.0/16.0,
       12.0/16.0,  4.0/16.0, 14.0/16.0,  6.0/16.0,
        3.0/16.0, 11.0/16.0,  1.0/16.0,  9.0/16.0,
       15.0/16.0,  7.0/16.0, 13.0/16.0,  5.0/16.0
    );
    return m[idx];
}

float computeShadow(vec3 N, vec3 L) {
    if (uUseShadow == 0) return 1.0;
    vec3 proj = vLightSpacePos.xyz / max(vLightSpacePos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.x < 0.01 || proj.x > 0.99 || proj.y < 0.01 || proj.y > 0.99 || proj.z > 0.999) {
        return 1.0;
    }
    float ndotl = max(dot(N, L), 0.0);
    float bias = max(0.0012, 0.0038 * (1.0 - ndotl));
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    float occ = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float depth = texture(uShadowMap, proj.xy + vec2(x, y) * texel * 1.45).r;
            occ += (proj.z - bias > depth) ? 1.0 : 0.0;
        }
    }
    return 1.0 - (occ / 9.0);
}

// 程序化 3 块影棚柔光箱 IBL 环境反射，无需外部 HDRI 贴图。
vec3 studioEnv(vec3 R, float rough, float isDark) {
    vec3 skyTop = isDark > 0.5 ? vec3(0.24, 0.30, 0.38) : vec3(0.95, 0.97, 1.00);
    vec3 horizon = isDark > 0.5 ? vec3(0.11, 0.14, 0.19) : vec3(0.74, 0.78, 0.82);
    vec3 ground = isDark > 0.5 ? vec3(0.04, 0.05, 0.07) : vec3(0.56, 0.60, 0.64);
    vec3 env = mix(horizon, skyTop, smoothstep(0.0, 0.75, R.y));
    env = mix(ground, env, smoothstep(-0.45, 0.05, R.y));

    float spread = 0.09 + 0.34 * rough;
    float topBox = exp(-pow((R.y - 0.82) / (spread * 1.3), 2.0) - pow((R.x + 0.18) / (spread * 2.2), 2.0));
    float sideBox = exp(-pow((R.x - 0.65) / (spread * 1.4), 2.0) - pow((R.y - 0.30) / (spread * 1.6), 2.0));
    float rimStrip = exp(-pow((R.z + 0.75) / (spread * 1.4), 2.0) - pow((R.y - 0.38) / (spread * 1.2), 2.0));
    float gain = isDark > 0.5 ? 0.85 : 1.15;
    env += vec3(1.00, 0.99, 0.97) * (topBox * 0.95 * gain);
    env += vec3(0.94, 0.97, 1.00) * (sideBox * 0.45 * gain);
    env += vec3(0.86, 0.94, 0.98) * (rimStrip * 0.35 * gain);
    return env;
}

vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float rough, float metal, vec3 F0) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NdotV = max(dot(N, V), 0.001);
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float D = distributionGGX(NdotH, rough);
    float G = geometrySmith(NdotV, NdotL, rough);
    vec3 F = fresnelSchlick(VdotH, F0);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

void main() {
    // 近机位车门抖动剖切：在左斜视角柔和淡出近侧外门板，让主驾下半身与方向盘清晰可见。
    if (uCutaway > 0.5) {
        float sideCoord = vWorldPos.x * uCutawaySign;
        if (sideCoord < -0.34 && vWorldPos.y < 0.16 && vWorldPos.y > -0.44
            && vWorldPos.z > -0.46 && vWorldPos.z < 0.36) {
            vec2 d = vec2((vWorldPos.z + 0.05) / 0.38, (vWorldPos.y + 0.14) / 0.28);
            float mask = clamp(1.0 - dot(d, d), 0.0, 1.0);
            float hole = mask * smoothstep(-0.34, -0.52, sideCoord) * 0.68;
            if (hole > bayer4(ivec2(gl_FragCoord.xy))) discard;
        }
    }

    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);
    if (uAlpha < 0.99 && dot(N, V) < 0.0) N = -N;
    float NdotV = clamp(abs(dot(N, V)), 0.0, 1.0);

    // 衣服圆领双色材质分割（人偶躯干深灰夹克 + 头颈浅陶瓷）。
    vec3 albedoSrgb = uColor;
    float rough = clamp(uRoughness, 0.06, 0.96);
    float headMask = 1.0;
    if (uCollarY > -9.0) {
        float collarCurve = uCollarY - 0.020 * clamp((vLocalPos.z + 0.05) * 9.0, 0.0, 1.0);
        headMask = smoothstep(collarCurve - 0.004, collarCurve + 0.004, vLocalPos.y);
        albedoSrgb = mix(uJacketColor, uColor, headMask);
        rough = mix(0.76, rough, headMask);
    }

    vec3 albedo = toLinear(albedoSrgb);
    float metal = clamp(uMetallic, 0.0, 1.0);
    vec3 F0 = mix(vec3(0.04), albedo, metal);

    // 三点影棚布光：主顶柔光（带阴影贴图）+ 侧补光 + 轮廓背光。
    vec3 keyDir = normalize(vec3(-0.38, 0.86, 0.36));
    vec3 fillDir = normalize(vec3(0.72, 0.40, -0.52));
    vec3 rimDir = normalize(vec3(0.28, 0.48, 0.83));

    float shadow = computeShadow(N, keyDir);
    float keyGain = uIsDark > 0.5 ? 2.15 : 2.35;
    float fillGain = uIsDark > 0.5 ? 0.85 : 1.05;
    float rimGain = uIsDark > 0.5 ? 0.72 : 0.62;

    vec3 Lo = vec3(0.0);
    Lo += evalLight(N, V, keyDir, vec3(1.00, 0.99, 0.97) * keyGain, albedo, rough, metal, F0) * mix(0.24, 1.0, shadow);
    Lo += evalLight(N, V, fillDir, vec3(0.92, 0.96, 1.00) * fillGain, albedo, rough, metal, F0);
    Lo += evalLight(N, V, rimDir, vec3(0.88, 0.95, 1.00) * rimGain, albedo, rough, metal, F0);

    // 清漆层（珍珠白陶土车身的克制光泽）。
    if (uClearcoat > 0.02) {
        vec3 H = normalize(V + keyDir);
        float ccD = distributionGGX(max(dot(N, H), 0.0), 0.14);
        float ccF = 0.04 + 0.96 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
        float ccSpec = ccD * ccF * 0.22 * max(dot(N, keyDir), 0.0) * mix(0.35, 1.0, shadow);
        vec3 ccEnv = studioEnv(reflect(-V, N), 0.12, uIsDark) * (0.04 + 0.96 * pow(1.0 - NdotV, 5.0));
        Lo += (vec3(ccSpec) + ccEnv * 0.32) * uClearcoat;
    }

    // 影棚环境漫反射与镜面 IBL。
    vec3 R = reflect(-V, N);
    vec3 envSpec = studioEnv(R, rough, uIsDark);
    vec3 envDiff = studioEnv(N, 0.92, uIsDark);
    vec3 Fenv = fresnelSchlick(NdotV, F0);
    vec3 kDenv = (vec3(1.0) - Fenv) * (1.0 - metal);
    float ambScale = uIsDark > 0.5 ? 0.42 : 0.48;
    vec3 ambient = (kDenv * albedo * envDiff * ambScale + envSpec * Fenv * (1.0 - rough * 0.72) * 0.46) * vAO;

    vec3 colorLin = ambient + Lo * mix(0.55, 1.0, vAO);

    // 无缝影棚地面：叠加真实投射阴影与车底模糊接触阴影，边缘渐隐融入背景墙。
    float alpha = uAlpha;
    if (uIsFloor > 0.5) {
        vec2 centered = (vWorldPos.xz - vec2(0.345 * uCutawaySign, 0.15)) / vec2(1.18, 2.25);
        float contact = exp(-dot(centered, centered) * 2.1);
        float shadowDarken = mix(uIsDark > 0.5 ? 0.55 : 0.76, 1.0, shadow);
        colorLin *= mix(1.0, uIsDark > 0.5 ? 0.35 : 0.62, contact * 0.68) * shadowDarken;
        float edgeR = length((vWorldPos.xz - vec2(0.345 * uCutawaySign, 0.15)) / vec2(2.35, 2.95));
        alpha *= 1.0 - smoothstep(0.55, 0.98, edgeR);
        if (alpha < 0.004) discard;
    }

    // 告警边缘光（正常驾驶强度为 0，触发告警时在相关身体部位浮现克制色光，头颈告警不染红衣领）。
    if (uAlertRimStrength > 0.01) {
        float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.4) * headMask;
        colorLin += toLinear(uAlertRimColor) * (rim * uAlertRimStrength * 1.45);
    }

    // 仅在自发光元素（眼部预警/高亮面板）上保留纯色发光。
    if (uEmission > 0.01) {
        colorLin = mix(colorLin, toLinear(uColor) * 1.25, uEmission);
    }

    // 主驾丢失搜寻态：变为克制的淡灰半透明轮廓。
    if (uGhost > 0.01) {
        vec3 ghostBase = toLinear(uIsDark > 0.5 ? vec3(0.45, 0.55, 0.66) : vec3(0.56, 0.62, 0.68));
        float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.0);
        colorLin = mix(colorLin, ghostBase * (0.65 + 0.85 * rim), uGhost);
        alpha *= 1.0 - 0.62 * uGhost;
    }

    vec3 mapped = acesToneMap(colorLin);
    vec3 srgb = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));
    FragColor = vec4(clamp(srgb, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}
"""

LINE_VERT = """#version 410 core
layout(location=0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uViewProj;
void main() {
    gl_Position = uViewProj * uModel * vec4(aPos, 1.0);
}
"""

LINE_FRAG = """#version 410 core
uniform vec3 uColor;
uniform float uAlpha;
uniform float uBoost;
out vec4 FragColor;
void main() {
    FragColor = clamp(vec4(uColor * uBoost, uAlpha), 0.0, 1.0);
}
"""

BEAM_VERT = """#version 410 core
layout(location=0) in vec3 aPos;

uniform vec3 uOrigin;
uniform vec3 uHit;
uniform vec3 uRight;
uniform vec3 uUp;
uniform float uRadiusStart;
uniform float uRadiusEnd;
uniform mat4 uViewProj;

out float vT;
out vec3 vNormal;
out vec3 vWorldPos;

void main() {
    float t = aPos.z;
    float r = mix(uRadiusStart, uRadiusEnd, t);
    vec3 radial = aPos.x * uRight + aPos.y * uUp;
    vec3 world = mix(uOrigin, uHit, t) + radial * r;
    vT = t;
    vNormal = normalize(radial);
    vWorldPos = world;
    gl_Position = uViewProj * vec4(world, 1.0);
}
"""

BEAM_FRAG = """#version 410 core
in float vT;
in vec3 vNormal;
in vec3 vWorldPos;

uniform vec3 uCameraPos;
uniform vec3 uColor;
uniform float uAlpha;
uniform float uTime;

out vec4 FragColor;

void main() {
    vec3 V = normalize(uCameraPos - vWorldPos);
    // 越远越柔和渐隐的半透明视线锥，保持克制通透。
    float core = pow(clamp(abs(dot(normalize(vNormal), V)), 0.0, 1.0), 1.25);
    float fade = smoothstep(0.0, 0.10, vT) * (1.0 - 0.42 * smoothstep(0.40, 1.0, vT));
    vec3 col = mix(uColor, vec3(1.0), core * 0.22);
    float a = uAlpha * core * fade;
    FragColor = vec4(clamp(col, 0.0, 1.0), clamp(a, 0.0, 0.88));
}
"""

DISC_VERT = """#version 410 core
layout(location=0) in vec3 aPos;

uniform mat4 uModel;
uniform mat4 uViewProj;

out vec2 vLocal;

void main() {
    vLocal = aPos.xy;
    gl_Position = uViewProj * (uModel * vec4(aPos, 1.0));
}
"""

DISC_FRAG = """#version 410 core
in vec2 vLocal;

uniform vec3 uColor;
uniform float uAlpha;
uniform float uTime;
uniform int uMode;

out vec4 FragColor;

void main() {
    float r = length(vLocal);
    if (r > 1.0) discard;
    float intensity = 0.0;

    if (uMode == 0) {
        // Fluent 简洁同心圆落点准星：中心实心圆点 + 清晰细外环 + 柔和底晕。
        float dotCore = smoothstep(0.24, 0.15, r) * 1.15;
        float ring = exp(-pow(abs(r - 0.56) * 18.0, 2.0)) * 0.92;
        float halo = exp(-r * r * 4.8) * 0.28;
        intensity = dotCore + ring + halo;
    } else {
        // 克制单圈呼吸告警环。
        float pulse = 0.48 + 0.24 * (0.5 + 0.5 * sin(uTime * 3.8));
        float ring = exp(-pow(abs(r - pulse) * 15.0, 2.0)) * 0.85;
        float soft = exp(-r * r * 5.0) * 0.22;
        intensity = ring + soft;
    }

    float a = clamp(intensity * uAlpha, 0.0, 0.95);
    if (a < 0.006) discard;
    vec3 col = mix(uColor, vec3(1.0), clamp(intensity * 0.18, 0.0, 0.35));
    FragColor = vec4(clamp(col, 0.0, 1.0), a);
}
"""


def compile_program(parent, vertex_src: str, fragment_src: str) -> QOpenGLShaderProgram:
    program = QOpenGLShaderProgram(parent)
    if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vertex_src):
        raise RuntimeError(f"Vertex shader compile failed: {program.log()}")
    if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fragment_src):
        raise RuntimeError(f"Fragment shader compile failed: {program.log()}")
    if not program.link():
        raise RuntimeError(f"Shader program link failed: {program.log()}")
    return program
