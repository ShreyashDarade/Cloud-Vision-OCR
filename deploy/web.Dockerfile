FROM node:22-slim AS build
WORKDIR /srv/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY web/ ./
RUN FOLIOTEXT_BUILD=docker npm run build

FROM node:22-slim
WORKDIR /srv/web
ENV NODE_ENV=production HOSTNAME=0.0.0.0 PORT=3000
COPY --from=build --chown=node /srv/web/.next/standalone ./
COPY --from=build --chown=node /srv/web/.next/static ./.next/static
COPY --from=build --chown=node /srv/web/public ./public
USER node
EXPOSE 3000
CMD ["node", "server.js"]
