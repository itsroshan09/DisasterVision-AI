FROM eclipse-temurin:21-jdk AS build
WORKDIR /app
COPY src src
RUN javac -encoding UTF-8 -d out src/*.java

FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build /app/out out
COPY web web
ENV HOST=0.0.0.0
USER 10001
EXPOSE 8080
CMD ["java","-Xmx1g","-cp","out","Server"]
