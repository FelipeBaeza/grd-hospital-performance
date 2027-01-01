# Web: se compila con Node y se sirve como archivos estáticos con Caddy, que además reenvía /api a la API.
FROM node:26-alpine AS construccion
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM caddy:2-alpine
COPY Caddyfile /etc/caddy/Caddyfile
COPY --from=construccion /app/dist /srv
EXPOSE 80 443
