# AI Agent image — build from monorepo root:
#   docker build -f services/ai-agent/Dockerfile -t guardrail-ai-agent:local .

FROM node:22-bookworm-slim AS build
WORKDIR /workspace
ENV CI=true
RUN corepack enable && corepack prepare pnpm@latest --activate

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY lib ./lib
COPY artifacts ./artifacts
COPY scripts ./scripts
COPY services/ai-agent ./services/ai-agent

RUN pnpm install --frozen-lockfile
RUN pnpm --filter @quamin/ai-agent run build

FROM node:22-bookworm-slim
WORKDIR /workspace/services/ai-agent
ENV NODE_ENV=production
COPY --from=build /workspace/node_modules /workspace/node_modules
COPY --from=build /workspace/services/ai-agent/dist ./dist
COPY --from=build /workspace/services/ai-agent/package.json ./package.json
# Workspace hoists dependencies to root node_modules
WORKDIR /workspace
USER node
CMD ["node", "--enable-source-maps", "services/ai-agent/dist/index.js"]
