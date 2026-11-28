# Stage 1: Build React + TypeScript bundle
FROM node:22-alpine AS builder
WORKDIR /app

COPY dashboard-web/package.json dashboard-web/package-lock.json ./
RUN npm ci

COPY dashboard-web/index.html dashboard-web/tsconfig.json dashboard-web/vite.config.ts ./
COPY dashboard-web/src ./src
COPY dashboard-web/public ./public
RUN npm run build

# Stage 2: Serve static bundle via Nginx
FROM nginx:1.27-alpine
COPY dashboard-web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
