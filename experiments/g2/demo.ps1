#requires -Version 5.1
<#
  G2 · HyDE — prepara o ambiente e roda o experimento com um único comando.

  .\experiments\g2\demo.ps1                                 # demonstração: S06 e C04, 1 repetição
  .\experiments\g2\demo.ps1 -Perguntas L01 S03 -Repeticoes 2
  .\experiments\g2\demo.ps1 -Completo                       # 24 perguntas x 3 repetições

  O que o script faz, nesta ordem:
    1. confere se o Docker Desktop está rodando;
    2. cria o container rag-g2 (pgvector, porta 5433) se ele não existir,
       ou liga o container se estiver parado;
    3. espera o PostgreSQL aceitar conexões;
    4. confere se o Ollama responde e se tem os dois modelos do experimento;
    5. define DATABASE_URL e OLLAMA_BASE_URL só para esta execução;
    6. roda experiments\g2\rodar.py com o Python do .venv.
#>
[CmdletBinding()]
param(
    [string[]]$Perguntas = @("S06", "C04"),
    [ValidateRange(1, 10)][int]$Repeticoes = 1,
    [switch]$Completo
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Raiz      = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Container = "rag-g2"
$Porta     = 5433
$Ollama    = "http://127.0.0.1:11434"
$Modelos   = @("llama3.2:3b", "embeddinggemma:300m")

function Passo([string]$texto) { Write-Host "==> $texto" -ForegroundColor Cyan }

Push-Location $Raiz
try {
    # 1. Docker ----------------------------------------------------------------
    Passo "Verificando o Docker"
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "O Docker Desktop não está rodando. Abra-o, espere ficar verde e rode de novo."
    }

    # 2. Container do banco -----------------------------------------------------
    $estado = docker ps -a --filter "name=^$Container$" --format "{{.State}}"
    if (-not $estado) {
        Passo "Criando o container $Container na porta $Porta"
        docker run --detach --name $Container --restart unless-stopped `
            --publish "127.0.0.1:${Porta}:5432" `
            -e POSTGRES_USER=rag -e POSTGRES_PASSWORD=rag -e POSTGRES_DB=rag `
            -v rag_g2_data:/var/lib/postgresql/data `
            pgvector/pgvector:pg16 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Não foi possível criar o container $Container." }
    } elseif ($estado -ne "running") {
        Passo "Ligando o container $Container"
        docker start $Container | Out-Null
    } else {
        Passo "Container $Container já está rodando"
    }
    $mapa = docker port $Container 5432
    if (-not ($mapa -match ":$Porta$")) {
        throw "O container $Container não está publicado na porta $Porta ($mapa). " +
              "Remova-o com 'docker rm -f $Container' e rode o script de novo."
    }

    # 3. Espera o PostgreSQL ------------------------------------------------------
    # -h 127.0.0.1 ignora o servidor temporário que a imagem sobe durante a inicialização.
    Passo "Esperando o PostgreSQL aceitar conexões"
    $pronto = $false
    for ($i = 0; $i -lt 60; $i++) {
        docker exec $Container pg_isready -h 127.0.0.1 -U rag -d rag *> $null
        if ($LASTEXITCODE -eq 0) { $pronto = $true; break }
        Start-Sleep -Seconds 1
    }
    if (-not $pronto) { throw "O PostgreSQL não ficou pronto em 60 s. Veja: docker logs $Container" }

    # 4. Ollama -------------------------------------------------------------------
    Passo "Verificando o Ollama e os modelos"
    try {
        $tags = Invoke-RestMethod -Uri "$Ollama/api/tags" -TimeoutSec 5
    } catch {
        throw "O Ollama não respondeu em $Ollama. Abra o Ollama e rode de novo."
    }
    $instalados = @($tags.models | ForEach-Object { $_.name })
    foreach ($modelo in $Modelos) {
        if ($instalados -notcontains $modelo) {
            throw "Falta o modelo $modelo. Rode: ollama pull $modelo"
        }
    }

    # 5. Variáveis desta execução ---------------------------------------------------
    $env:DATABASE_URL    = "postgresql://rag:rag@127.0.0.1:$Porta/rag"
    $env:OLLAMA_BASE_URL = $Ollama

    # 6. Experimento ------------------------------------------------------------------
    $Python = Join-Path $Raiz ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) { throw "Não encontrei $Python. Crie o ambiente com: uv sync --frozen" }

    $argumentos = @("experiments\g2\rodar.py")
    if ($Completo) {
        Passo "Rodando o experimento completo (24 perguntas x 3 repetições)"
    } else {
        Passo "Rodando: $($Perguntas -join ', ') com $Repeticoes repetição(ões)"
        $argumentos += @("--only") + $Perguntas + @("--repeats", "$Repeticoes")
    }
    & $Python @argumentos
    if ($LASTEXITCODE -ne 0) { throw "O rodar.py terminou com erro (código $LASTEXITCODE)." }

    $ultima = Get-ChildItem "experiments\g2\results" -Directory |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($ultima) {
        Passo "Tabelas desta rodada: $(Join-Path $ultima.FullName 'tabelas.md')"
    }
} finally {
    Pop-Location
}
